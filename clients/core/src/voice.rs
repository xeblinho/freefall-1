//! Hands-free voice for the terminal clients (`--voice`).
//!
//! The microphone gives PCM16 24 kHz mono (the protocol's `audio_in`). An
//! energy detector with an adaptive noise floor finds where speech starts
//! and ends; the run streams the speech to the brain as it is spoken (with a
//! short lead-in, so the first syllable is not cut) and sends
//! `input.audio.end` once the speaker has paused. The brain transcribes it
//! and starts the task, as for the Mac app's push to talk.
//!
//! Replies the brain speaks (`voice_out`, kind 3) go to a [`Player`]. While
//! one plays, and for [`ECHO_TAIL`] after, the microphone's audio is dropped:
//! the client never hears its own reply as a new request (half duplex; Esc
//! twice or `freefall-linux stop` still stop everything).
//!
//! The rules here are pure and tested on any OS; the Linux binary supplies a
//! PipeWire microphone and player (`pw-record` and `pw-play`).

use std::collections::VecDeque;
use std::time::Duration;

/// Samples per second of `audio_in` and `voice_out`.
pub const RATE: usize = 24_000;
/// One detector frame: 20 ms of PCM16.
pub const FRAME_BYTES: usize = RATE / 50 * 2;
/// Speech kept from before the detector fired.
pub const LEAD_IN: Duration = Duration::from_millis(300);
/// After a reply stops playing, its echo can still reach the microphone.
pub const ECHO_TAIL: Duration = Duration::from_millis(350);
/// The brain transcribes at most this much at once (server MAX_TALK_S is longer).
pub const MAX_UTTERANCE: Duration = Duration::from_secs(30);

/// A microphone: PCM16 24 kHz mono in any chunk size.
pub trait Mic {
    /// The next chunk, or None when none came within `timeout`. An error
    /// ends the voice run (the recorder exited).
    fn read(&mut self, timeout: Duration) -> Result<Option<Vec<u8>>, String>;
    /// Drop what was recorded and not read yet (the user talked while a
    /// task ran: that is not the next request).
    fn flush(&mut self) {}
}

/// Where the brain's spoken replies go (PCM16 24 kHz mono). Must not block
/// for long: the session reads the brain between calls.
pub type Player = Box<dyn FnMut(&[u8])>;

/// What a voice run needs from the OS.
pub struct VoiceIo {
    pub mic: Box<dyn Mic>,
    pub player: Option<Player>,
}

/// How long `pcm` (PCM16 24 kHz mono) plays.
pub fn duration_of(pcm: &[u8]) -> Duration {
    Duration::from_secs_f64(pcm.len() as f64 / 2.0 / RATE as f64)
}

/// Level of one frame in dBFS (-120 for silence).
pub fn rms_dbfs(pcm: &[u8]) -> f64 {
    let n = pcm.len() / 2;
    if n == 0 {
        return -120.0;
    }
    let sum: f64 = pcm
        .chunks_exact(2)
        .map(|b| {
            let s = i16::from_le_bytes([b[0], b[1]]) as f64;
            s * s
        })
        .sum();
    let rms = (sum / n as f64).sqrt();
    if rms <= 0.0 {
        -120.0
    } else {
        20.0 * (rms / 32768.0).log10()
    }
}

/// What the detector says about one frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VadEvent {
    /// Still silence; nothing to send.
    Quiet,
    /// Speech started: send these bytes (the lead-in and this frame).
    Start(Vec<u8>),
    /// Speech goes on (or a pause inside it): send this frame.
    Speech(Vec<u8>),
    /// The speaker paused long enough, or spoke past [`MAX_UTTERANCE`]: send
    /// this frame, then `input.audio.end`.
    End(Vec<u8>),
}

/// Energy speech detector with an adaptive noise floor.
///
/// Speech starts when `START_FRAMES` frames in a row are `START_DB` over the
/// floor; it ends after a pause that grows with how long the speaker has
/// talked (500 ms plus 800 ms per second of speech, at most 2.5 s: the
/// brain's own "adaptive" hands-free wait, config `voice_hangover`), so a
/// short command ends quickly and a pause between two sentences does not.
/// Noise escape: a sound that stays within `STEADY_DB` of one level for a
/// second (a fan, a hum close to the mic) is not speech, which rises and
/// falls from syllable to syllable: the utterance ends and the floor moves
/// up to that sound.
pub struct Vad {
    floor: f64,
    lead: VecDeque<Vec<u8>>,
    loud_run: usize,
    talking: bool,
    spoken: Duration,
    quiet: Duration,
    total: Duration,
    recent: VecDeque<f64>,
    pending: Vec<u8>,
}

const START_DB: f64 = 12.0;
const STAY_DB: f64 = 7.0;
const START_FRAMES: usize = 3;
/// Speech is never quieter than this, whatever the floor says.
const MIN_SPEECH_DB: f64 = -50.0;
const FRAME: Duration = Duration::from_millis(20);
const STEADY_DB: f64 = 4.0;
const STEADY_FRAMES: usize = 50;

impl Default for Vad {
    fn default() -> Self {
        Self::new()
    }
}

impl Vad {
    pub fn new() -> Self {
        Vad {
            floor: -60.0,
            lead: VecDeque::new(),
            loud_run: 0,
            talking: false,
            spoken: Duration::ZERO,
            quiet: Duration::ZERO,
            total: Duration::ZERO,
            recent: VecDeque::new(),
            pending: Vec::new(),
        }
    }

    /// Whether speech has started and not ended yet.
    pub fn talking(&self) -> bool {
        self.talking
    }

    /// The pause that ends an utterance after `spoken` of speech.
    pub fn hangover(spoken: Duration) -> Duration {
        (Duration::from_millis(500) + spoken.mul_f64(0.8)).min(Duration::from_millis(2500))
    }

    /// Forget everything (the mic was muted, a reply played).
    pub fn reset(&mut self) {
        let floor = self.floor;
        *self = Vad::new();
        self.floor = floor;
    }

    /// Feed any amount of audio; one event per whole 20 ms frame.
    pub fn feed(&mut self, pcm: &[u8]) -> Vec<VadEvent> {
        self.pending.extend_from_slice(pcm);
        let mut events = Vec::new();
        while self.pending.len() >= FRAME_BYTES {
            let frame: Vec<u8> = self.pending.drain(..FRAME_BYTES).collect();
            events.push(self.frame(frame));
        }
        events
    }

    fn frame(&mut self, frame: Vec<u8>) -> VadEvent {
        let db = rms_dbfs(&frame);
        if !self.talking {
            let loud = db >= MIN_SPEECH_DB && db >= self.floor + START_DB;
            if loud {
                self.loud_run += 1;
            } else {
                self.loud_run = 0;
                // The floor follows quiet frames quickly down and slowly up.
                let k = if db < self.floor { 0.3 } else { 0.03 };
                self.floor += (db - self.floor) * k;
            }
            self.lead.push_back(frame);
            let keep = (LEAD_IN.as_millis() / FRAME.as_millis()) as usize + START_FRAMES;
            while self.lead.len() > keep {
                self.lead.pop_front();
            }
            if self.loud_run >= START_FRAMES {
                self.talking = true;
                self.spoken = FRAME * START_FRAMES as u32;
                self.quiet = Duration::ZERO;
                self.total = FRAME * self.lead.len() as u32;
                self.recent.clear();
                let start: Vec<u8> = self.lead.drain(..).flatten().collect();
                return VadEvent::Start(start);
            }
            return VadEvent::Quiet;
        }
        self.total += FRAME;
        if db >= MIN_SPEECH_DB && db >= self.floor + STAY_DB {
            self.spoken += FRAME;
            self.quiet = Duration::ZERO;
            // Only sound that keeps the utterance open can be a hum.
            self.recent.push_back(db);
            if self.recent.len() > STEADY_FRAMES {
                self.recent.pop_front();
            }
        } else {
            self.quiet += FRAME;
            self.recent.clear();
        }
        let steady = self.recent.len() == STEADY_FRAMES && {
            let (lo, hi) = self
                .recent
                .iter()
                .fold((f64::MAX, f64::MIN), |(lo, hi), &d| (lo.min(d), hi.max(d)));
            hi - lo < STEADY_DB
        };
        if steady {
            self.floor = self.recent.iter().sum::<f64>() / STEADY_FRAMES as f64;
        }
        if steady || self.quiet >= Self::hangover(self.spoken) || self.total >= MAX_UTTERANCE {
            self.talking = false;
            self.loud_run = 0;
            return VadEvent::End(frame);
        }
        VadEvent::Speech(frame)
    }
}

/// A microphone that plays back given chunks, then reports silence (tests and `--fake`).
pub struct FakeMic {
    chunks: VecDeque<Vec<u8>>,
    /// After the chunks: silence (Some) or the end of the recording (None).
    pub then_silence: bool,
}

impl FakeMic {
    pub fn new(chunks: impl IntoIterator<Item = Vec<u8>>) -> Self {
        FakeMic {
            chunks: chunks.into_iter().collect(),
            then_silence: false,
        }
    }
}

impl Mic for FakeMic {
    fn read(&mut self, _timeout: Duration) -> Result<Option<Vec<u8>>, String> {
        match self.chunks.pop_front() {
            Some(c) => Ok(Some(c)),
            None if self.then_silence => Ok(Some(vec![0; FRAME_BYTES])),
            None => Err("the recording ended".into()),
        }
    }
}

/// `ms` of speech-like sound: a tone whose level moves between `db` and
/// `db - 12` every 100 ms, as syllables do (tests).
pub fn speechy(ms: u64, db: f64) -> Vec<u8> {
    (0..ms / 100)
        .flat_map(|i| tone(100, if i % 2 == 0 { db } else { db - 12.0 }))
        .collect()
}

/// `ms` of a tone at `db` dBFS (PCM16 24 kHz), for tests.
pub fn tone(ms: u64, db: f64) -> Vec<u8> {
    let n = RATE as u64 * ms / 1000;
    let amp = 32767.0 * 10f64.powf(db / 20.0) * std::f64::consts::SQRT_2;
    (0..n)
        .flat_map(|i| {
            let s = (amp * (2.0 * std::f64::consts::PI * 220.0 * i as f64 / RATE as f64).sin()) as i16;
            s.to_le_bytes()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(vad: &mut Vad, pcm: &[u8]) -> Vec<VadEvent> {
        vad.feed(pcm).into_iter().filter(|e| *e != VadEvent::Quiet).collect()
    }

    #[test]
    fn levels() {
        assert_eq!(rms_dbfs(&[]), -120.0);
        assert_eq!(rms_dbfs(&[0, 0, 0, 0]), -120.0);
        assert!((rms_dbfs(&tone(100, -20.0)) + 20.0).abs() < 0.2);
    }

    #[test]
    fn speech_starts_with_its_lead_in_and_ends_after_a_pause() {
        let mut vad = Vad::new();
        assert!(run(&mut vad, &tone(1000, -70.0)).is_empty()); // quiet room
        let events = run(&mut vad, &speechy(800, -25.0));
        let VadEvent::Start(start) = &events[0] else {
            panic!("{events:?}")
        };
        // The lead-in (300 ms) and the three frames that started it.
        assert_eq!(start.len(), FRAME_BYTES * (15 + 3));
        assert!(events[1..].iter().all(|e| matches!(e, VadEvent::Speech(_))));
        assert!(vad.talking());
        // 800 ms spoken (the three start frames among them): the pause that ends it is 500 + 640 ms.
        let after = run(&mut vad, &tone(1500, -70.0));
        let end = after.iter().position(|e| matches!(e, VadEvent::End(_))).unwrap();
        assert_eq!(end + 1, 57); // 1140 ms in 20 ms frames, the end frame included
        assert!(!vad.talking());
    }

    #[test]
    fn a_pause_between_sentences_does_not_end_it() {
        let mut vad = Vad::new();
        run(&mut vad, &tone(500, -70.0));
        run(&mut vad, &speechy(1800, -25.0));
        let events = run(&mut vad, &tone(1000, -70.0));
        assert!(events.iter().all(|e| matches!(e, VadEvent::Speech(_))));
        assert!(vad.talking());
    }

    #[test]
    fn a_click_is_not_speech() {
        let mut vad = Vad::new();
        run(&mut vad, &tone(500, -70.0));
        let mut click = tone(40, -10.0); // two loud frames only
        click.extend(tone(500, -70.0));
        assert!(run(&mut vad, &click).is_empty());
    }

    #[test]
    fn a_steady_hum_raises_the_floor_instead_of_talking_forever() {
        let mut vad = Vad::new();
        // A fan at -45 dBFS from the start: the floor climbs to it, so it is no speech.
        let first = run(&mut vad, &tone(200, -45.0));
        let rest = run(&mut vad, &tone(8000, -45.0));
        let started = first
            .iter()
            .chain(&rest)
            .filter(|e| matches!(e, VadEvent::Start(_)))
            .count();
        // It may start once before the floor has climbed, but it ends and never stays open.
        assert!(started <= 1);
        assert!(!vad.talking());
    }

    #[test]
    fn an_utterance_ends_at_the_cap() {
        let mut vad = Vad::new();
        run(&mut vad, &tone(500, -70.0));
        let events = run(&mut vad, &speechy(31_000, -25.0));
        assert!(events.iter().any(|e| matches!(e, VadEvent::End(_))));
    }

    #[test]
    fn hangover_grows_with_speech_and_is_capped() {
        assert_eq!(Vad::hangover(Duration::ZERO), Duration::from_millis(500));
        assert_eq!(Vad::hangover(Duration::from_secs(2)), Duration::from_millis(2100));
        assert_eq!(Vad::hangover(Duration::from_secs(20)), Duration::from_millis(2500));
    }

    #[test]
    fn durations() {
        assert_eq!(duration_of(&vec![0; RATE * 2]), Duration::from_secs(1));
    }
}
