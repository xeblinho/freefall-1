//! Microphone and speaker for `--voice`, through PipeWire's own tools.
//!
//! `pw-record --raw` writes PCM16 24 kHz mono to its stdout and `pw-play
//! --raw` reads it from stdin (pw-cat(1): with FILE `-`, raw samples are
//! streamed). PipeWire picks the default source and sink and converts the
//! rate, so this needs no audio library and no build-time C dependency. A
//! reader thread and a writer thread keep the pipes off the session loop:
//! a reply is handed over at once and plays while the brain is read.
//!
//! `FREEFALL_PW_RECORD` and `FREEFALL_PW_PLAY` name other programs (they get
//! the same arguments), for a PipeWire install outside PATH.

use std::io::{Read, Write};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::thread;
use std::time::Duration;

use freefall_client_core::voice::{Mic, Player, RATE};

/// The raw stream both tools use: PCM16 little endian, mono, 24 kHz.
pub fn raw_args() -> Vec<String> {
    ["--raw", "--format", "s16", "--channels", "1", "--rate"]
        .iter()
        .map(|s| s.to_string())
        .chain([RATE.to_string(), "-".to_string()])
        .collect()
}

fn tool(env: &str, default: &str) -> Command {
    let program = std::env::var(env).ok().filter(|p| !p.trim().is_empty());
    let mut cmd = Command::new(program.as_deref().unwrap_or(default));
    cmd.args(raw_args());
    cmd
}

/// Bytes the reader hands over at a time: 40 ms.
const CHUNK: usize = RATE / 25 * 2;

/// The microphone: `pw-record` on the default source.
pub struct PwMic {
    child: Child,
    rx: Receiver<Vec<u8>>,
}

impl PwMic {
    pub fn start() -> Result<PwMic, String> {
        PwMic::spawn(tool("FREEFALL_PW_RECORD", "pw-record"))
    }

    /// Run `cmd` and read its stdout as the microphone.
    pub fn spawn(mut cmd: Command) -> Result<PwMic, String> {
        let mut child = cmd
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("cannot start the microphone recorder (pw-record, from PipeWire): {e}"))?;
        let mut out = child.stdout.take().ok_or("the microphone recorder has no output")?;
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let mut buf = vec![0u8; CHUNK];
            let mut odd: Option<u8> = None;
            loop {
                match out.read(&mut buf) {
                    Ok(0) | Err(_) => return, // the sender drops: read() reports the end
                    Ok(n) => {
                        // Whole samples only, carried across reads.
                        let mut chunk = Vec::with_capacity(n + 1);
                        chunk.extend(odd.take());
                        chunk.extend_from_slice(&buf[..n]);
                        if chunk.len() % 2 == 1 {
                            odd = chunk.pop();
                        }
                        if tx.send(chunk).is_err() {
                            return;
                        }
                    }
                }
            }
        });
        Ok(PwMic { child, rx })
    }
}

impl Mic for PwMic {
    fn read(&mut self, timeout: Duration) -> Result<Option<Vec<u8>>, String> {
        match self.rx.recv_timeout(timeout) {
            Ok(chunk) => Ok(Some(chunk)),
            Err(RecvTimeoutError::Timeout) => Ok(None),
            Err(RecvTimeoutError::Disconnected) => Err(
                "the microphone recorder stopped (pw-record): is PipeWire running and a microphone connected?".into(),
            ),
        }
    }

    fn flush(&mut self) {
        while self.rx.try_recv().is_ok() {}
    }
}

impl Drop for PwMic {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// A [`PwMic`] that opens on its first read: the microphone stays closed
/// until the run listens, after the consent question.
#[derive(Default)]
pub struct LazyMic {
    mic: Option<PwMic>,
}

impl Mic for LazyMic {
    fn read(&mut self, timeout: Duration) -> Result<Option<Vec<u8>>, String> {
        if self.mic.is_none() {
            self.mic = Some(PwMic::start()?);
        }
        self.mic.as_mut().expect("opened above").read(timeout)
    }

    fn flush(&mut self) {
        if let Some(mic) = &mut self.mic {
            mic.flush();
        }
    }
}

/// The speaker: one `pw-play` on the default sink, fed by a writer thread.
/// A player that cannot start or that exits plays nothing; the run goes on.
pub struct PwPlayer {
    tx: Sender<Vec<u8>>,
}

impl PwPlayer {
    pub fn start() -> Result<PwPlayer, String> {
        PwPlayer::spawn(tool("FREEFALL_PW_PLAY", "pw-play"))
    }

    pub fn spawn(mut cmd: Command) -> Result<PwPlayer, String> {
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("cannot start the speaker (pw-play, from PipeWire): {e}"))?;
        let mut stdin = child.stdin.take().ok_or("the speaker takes no input")?;
        let (tx, rx) = mpsc::channel::<Vec<u8>>();
        thread::spawn(move || {
            for pcm in rx {
                if stdin.write_all(&pcm).and_then(|_| stdin.flush()).is_err() {
                    break;
                }
            }
            drop(stdin); // end of input: pw-play plays what it has and exits
            let _ = child.wait();
        });
        Ok(PwPlayer { tx })
    }

    /// The core's player: hands each reply to the writer thread.
    pub fn into_player(self) -> Player {
        let tx = self.tx;
        Box::new(move |pcm: &[u8]| {
            let _ = tx.send(pcm.to_vec());
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_tools_get_raw_pcm16_mono_24k_on_stdio() {
        assert_eq!(
            raw_args(),
            ["--raw", "--format", "s16", "--channels", "1", "--rate", "24000", "-"]
        );
    }

    #[test]
    fn the_mic_hands_over_whole_samples_then_reports_its_end() {
        let mut cmd = Command::new("sh");
        cmd.args(["-c", "head -c 4801 /dev/zero"]); // one odd byte at the end
        let mut mic = PwMic::spawn(cmd).unwrap();
        let mut got = 0;
        loop {
            match mic.read(Duration::from_secs(5)) {
                Ok(Some(chunk)) => {
                    assert_eq!(chunk.len() % 2, 0);
                    got += chunk.len();
                }
                Ok(None) => panic!("timed out"),
                Err(e) => {
                    assert!(e.contains("pw-record"));
                    break;
                }
            }
        }
        assert_eq!(got, 4800);
    }

    #[test]
    fn a_missing_recorder_is_a_clear_error() {
        let err = PwMic::spawn(Command::new("/nonexistent/pw-record")).err().unwrap();
        assert!(err.contains("pw-record"), "{err}");
    }

    #[test]
    fn the_player_writes_every_reply_in_order() {
        let dir = std::env::temp_dir().join(format!("freefall-player-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("played.raw");
        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg(format!("cat > '{}'", out.display()));
        let player = PwPlayer::spawn(cmd).unwrap();
        {
            let mut play = player.into_player();
            play(&[1, 0, 2, 0]);
            play(&[3, 0]);
        } // dropped: the writer ends and the tool exits
        let mut bytes = Vec::new();
        for _ in 0..50 {
            bytes = std::fs::read(&out).unwrap_or_default();
            if bytes.len() == 6 {
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(bytes, [1, 0, 2, 0, 3, 0]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
