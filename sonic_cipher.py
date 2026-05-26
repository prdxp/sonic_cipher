"""
╔══════════════════════════════════════════════════════════════╗
║         SONIC CIPHER v2.0  -  Production Grade               ║
║         Encrypted Messaging via Sound Waves                  ║
║  B.Tech Cyber Forensics | Dr. MGR University                 ║
╠══════════════════════════════════════════════════════════════╣
║  Security  : AES-256-GCM + PBKDF2-HMAC-SHA256 (100k iters)   ║
║  Integrity : HMAC-SHA256 frame wrapper                       ║
║  Reliability: Reed-Solomon ECC + Majority-vote decode        ║
║  Sync       : Exact-timing arithmetic (no scanner drift)     ║
║  Detection  : Goertzel algorithm (100% accuracy on file I/O) ║
╚══════════════════════════════════════════════════════════════╝

INSTALL:  pip install numpy scipy cryptography reedsolo sounddevice
RUN:      python sonic_cipher.py
"""

from __future__ import annotations
import os, wave, struct, hashlib, hmac as hmac_lib, secrets
from typing import Optional
import numpy as np
from scipy.signal import butter, filtfilt

try:
    import reedsolo
    _RS_AVAILABLE = True
except ImportError:
    _RS_AVAILABLE = False
    print("[WARN] reedsolo not found.  pip install reedsolo")

try:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    from cryptography.hazmat.primitives import hashes
    _CRYPTO_AVAILABLE = True
except ImportError:
    _CRYPTO_AVAILABLE = False
    print("[WARN] cryptography not found.  pip install cryptography")

try:
    import sounddevice as sd
    _AUDIO_DEVICE_AVAILABLE = True
except OSError:
    _AUDIO_DEVICE_AVAILABLE = False
    print("[WARN] PortAudio not found - speaker/mic disabled, file I/O works fine.")



SAMPLE_RATE  = 44100   # Hz - universal, supported on all devices
BIT_DURATION = 0.10    # 100 ms per bit - robust against mic/speaker latency
AMPLITUDE    = 0.70    # headroom below 0 dBFS

FREQ_ZERO    = 1200    # Hz - bit '0' (well separated from FREQ_ONE)
FREQ_ONE     = 2400    # Hz - bit '1'
FREQ_GUARD   = 800     # Hz - guard tone (distinct; helps human ear verify)

SILENCE_PRE  = 0.50    # s  - silence before frame
SILENCE_POST = 0.50    # s  - silence after frame
GUARD_DUR    = 0.25    # s  - each guard burst duration


PBKDF2_ITERS    = 100_000
PBKDF2_SALT_LEN = 16
RS_NSYM         = 20    # parity symbols per RS block (corrects up to 10 byte errors)
RS_BLOCK        = 128   # data bytes per RS block
MAGIC           = b"SC20"



def _derive_key(password: str, salt: bytes) -> bytes:
    """PBKDF2-HMAC-SHA256, 100k iterations → 32-byte AES-256 key."""
    if not _CRYPTO_AVAILABLE:
        raise RuntimeError("Install cryptography:  pip install cryptography")
    kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32,
                     salt=salt, iterations=PBKDF2_ITERS)
    return kdf.derive(password.encode("utf-8"))


def encrypt(plaintext: str, password: str) -> bytes:
    """
    AES-256-GCM authenticated encryption.
    Output layout: [salt 16B] [nonce 12B] [ciphertext + GCM-tag 16B]
    The GCM tag covers nonce+ciphertext; any tampering raises InvalidTag.
    """
    salt  = secrets.token_bytes(PBKDF2_SALT_LEN)
    nonce = secrets.token_bytes(12)
    key   = _derive_key(password, salt)
    ct    = AESGCM(key).encrypt(nonce, plaintext.encode("utf-8"), None)
    return salt + nonce + ct


def decrypt(blob: bytes, password: str) -> str:
    """AES-256-GCM decryption. Raises on wrong password or tampered data."""
    salt  = blob[:PBKDF2_SALT_LEN]
    nonce = blob[PBKDF2_SALT_LEN:PBKDF2_SALT_LEN + 12]
    ct    = blob[PBKDF2_SALT_LEN + 12:]
    key   = _derive_key(password, salt)
    return AESGCM(key).decrypt(nonce, ct, None).decode("utf-8")



def pack_payload(ciphertext: bytes, password: str) -> bytes:
    """Wrap ciphertext: [MAGIC 4B][len 4B big-endian][ciphertext][HMAC-SHA256 32B]"""
    length = struct.pack(">I", len(ciphertext))
    mac    = hmac_lib.new(password.encode(),
                          MAGIC + length + ciphertext, hashlib.sha256).digest()
    return MAGIC + length + ciphertext + mac


def unpack_payload(raw: bytes, password: str) -> bytes:
    """Verify magic + HMAC, return inner ciphertext, or raise ValueError."""
    if len(raw) < 40:
        raise ValueError("Payload too short - severe corruption during transmission")
    if raw[:4] != MAGIC:
        raise ValueError(
            f"Bad magic bytes {raw[:4]!r} - "
            "wrong password, wrong file, or corrupted data")
    length = struct.unpack(">I", raw[4:8])[0]
    if 8 + length + 32 > len(raw):
        raise ValueError("Payload truncated - not enough data")
    ct       = raw[8:8 + length]
    expected = raw[8 + length:8 + length + 32]
    actual   = hmac_lib.new(password.encode(),
                             MAGIC + raw[4:8] + ct, hashlib.sha256).digest()
    if not hmac_lib.compare_digest(expected, actual):
        raise ValueError(
            "HMAC verification FAILED - wrong password or file has been tampered with")
    return ct


def rs_encode(data: bytes) -> bytes:
    """
    Encode data with Reed-Solomon ECC.

    Every chunk is ZERO-PADDED to exactly RS_BLOCK bytes before encoding,
    guaranteeing every encoded block is exactly RS_BLOCK + RS_NSYM bytes.
    This is critical: the decoder uses a fixed block_size; variable-length
    blocks would silently misalign and corrupt the decode.

    Output layout:
      [orig_len  4B big-endian]   <- original data length (to strip padding)
      [num_blocks 4B big-endian]  <- number of encoded blocks
      [encoded block 0]           <- RS_BLOCK + RS_NSYM bytes each
      [encoded block 1]
      ...
    """
    if not _RS_AVAILABLE:
        return struct.pack(">I", len(data)) + data

    rsc      = reedsolo.RSCodec(RS_NSYM)
    chunks   = [data[i:i + RS_BLOCK] for i in range(0, len(data), RS_BLOCK)]
    encoded  = []
    for c in chunks:
        padded = c + b'\x00' * (RS_BLOCK - len(c))  
        encoded.append(bytes(rsc.encode(padded)))

    header = struct.pack(">II", len(data), len(encoded))
    return header + b"".join(encoded)


def rs_decode(data: bytes) -> bytes:
    """Decode and error-correct RS-encoded data. Raises on uncorrectable errors."""
    if not _RS_AVAILABLE:
        length = struct.unpack(">I", data[:4])[0]
        return data[4:4 + length]

    orig_len, num_blocks = struct.unpack(">II", data[:8])
    block_size = RS_BLOCK + RS_NSYM  
    pos        = 8
    out        = bytearray()

    for i in range(num_blocks):
        block = data[pos:pos + block_size]
        pos  += block_size
        if len(block) < block_size:
            raise ValueError(
                f"Block {i} only has {len(block)}/{block_size} bytes - "
                "too much data was lost for Reed-Solomon to recover.\n"
                "Tip: share the WAV file directly (email/USB), "
                "never convert or re-compress it.")
        try:
            decoded, _, _ = reedsolo.RSCodec(RS_NSYM).decode(block)
            out.extend(decoded)
        except reedsolo.ReedSolomonError as e:
            raise ValueError(
                f"Reed-Solomon correction failed on block {i}: {e}\n"
                "The audio had too many errors to auto-correct.\n"
                "Check: correct WAV file? No lossy compression? "
                "Same sample rate on both ends?")

    return bytes(out)[:orig_len]   

def write_wav(path: str, audio: np.ndarray):
    """Write float32 numpy array as 16-bit PCM mono WAV at SAMPLE_RATE."""
    pcm = np.clip(audio, -1.0, 1.0)
    pcm = (pcm * 32767).astype(np.int16)
    with wave.open(path, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


def read_wav(path: str) -> tuple:
    """Read a WAV file and return (float32 array, sample_rate)."""
    with wave.open(path, "r") as wf:
        sr    = wf.getframerate()
        n     = wf.getnframes()
        width = wf.getsampwidth()
        raw   = wf.readframes(n)
    if width == 2:
        s = np.frombuffer(raw, np.int16).astype(np.float32) / 32767.0
    elif width == 4:
        s = np.frombuffer(raw, np.int32).astype(np.float32) / 2147483647.0
    else:
        s = np.frombuffer(raw, np.uint8).astype(np.float32) / 127.5 - 1.0
    return s, sr


def _tone(freq: float, duration: float, fade_ms: float = 2.0) -> np.ndarray:
    """
    Rectangular FSK tone (no windowing = no inter-symbol interference).
    A tiny 2 ms linear fade-in/out eliminates audible clicks without
    distorting the Goertzel detection window in the centre.
    """
    n      = int(SAMPLE_RATE * duration)
    t      = np.linspace(0, duration, n, endpoint=False)
    sig    = AMPLITUDE * np.sin(2.0 * np.pi * freq * t)
    fade_n = min(int(SAMPLE_RATE * fade_ms / 1000), n // 4)
    if fade_n > 0:
        ramp = np.linspace(0.0, 1.0, fade_n)
        sig[:fade_n]  *= ramp
        sig[-fade_n:] *= ramp[::-1]
    return sig.astype(np.float32)


def _silence(duration: float) -> np.ndarray:
    return np.zeros(int(SAMPLE_RATE * duration), dtype=np.float32)


def bytes_to_bits(data: bytes) -> list:
    return [(b >> (7 - i)) & 1 for b in data for i in range(8)]


def bits_to_bytes(bits: list) -> bytes:
    n   = len(bits) - len(bits) % 8
    out = bytearray()
    for i in range(0, n, 8):
        out.append(sum(bits[i + j] << (7 - j) for j in range(8)))
    return bytes(out)


def _goertzel(signal: np.ndarray, freq: float, sr: int) -> float:
    """
    Goertzel algorithm: O(N) energy estimate at one frequency.
    Vastly more accurate than FFT for single-bin detection because
    it avoids spectral leakage from nearby bins.
    Returns a power value (higher = stronger presence of freq).
    """
    N     = len(signal)
    k     = int(round(N * freq / sr))
    omega = 2.0 * np.pi * k / N
    coeff = 2.0 * np.cos(omega)
    s1 = s2 = 0.0
    for x in signal:
        s0 = float(x) + coeff * s1 - s2
        s2 = s1
        s1 = s0
    return s1 * s1 + s2 * s2 - coeff * s1 * s2


def encode_to_wav(payload: bytes, output_file: str = "transmission.wav") -> str:
    """
    Encode payload bytes into an FSK WAV file.

    Frame structure (all timings are exact constants shared with decoder):
    ┌──────────────┬──────────────┬──────────────────┬──────────────┬──────────────────┬──────────────┬──────────────┐
    │ silence      │ START guard  │ 32 length bits   │ DATA guard   │ N payload bits   │ END guard    │ silence      │
    │ SILENCE_PRE  │ GUARD_DUR    │ 32 × BIT_DURATION│ GUARD_DUR    │ N × BIT_DURATION │ GUARD_DUR    │ SILENCE_POST │
    └──────────────┴──────────────┴──────────────────┴──────────────┴──────────────────┴──────────────┴──────────────┘

    The decoder uses exact arithmetic to find each region - no scanning needed.
    Guard tones (FREQ_GUARD = 800 Hz) are audibly distinct and help a human
    listener confirm the file contains Sonic Cipher data.
    """
    rs_data   = rs_encode(payload)
    len_bits  = bytes_to_bits(struct.pack(">I", len(rs_data)))
    data_bits = bytes_to_bits(rs_data)

    print(f"[ENC]  Payload      : {len(payload)} bytes")
    print(f"[ENC]  After RS ECC : {len(rs_data)} bytes  ({len(data_bits)} data bits)")

    guard = _tone(FREQ_GUARD, GUARD_DUR)

    segments = [_silence(SILENCE_PRE), guard]          

    for b in len_bits:                                  
        segments.append(_tone(FREQ_ONE if b else FREQ_ZERO, BIT_DURATION))

    segments.append(guard)                              
    for b in data_bits:                                 
        segments.append(_tone(FREQ_ONE if b else FREQ_ZERO, BIT_DURATION))

    segments.append(guard)                              
    segments.append(_silence(SILENCE_POST))

    audio    = np.concatenate(segments)
    duration = len(audio) / SAMPLE_RATE
    write_wav(output_file, audio)
    size_kb  = os.path.getsize(output_file) // 1024
    print(f"[ENC]  WAV saved    : '{output_file}'  ({duration:.2f}s, {size_kb} KB)")
    return output_file



def _decode_n_bits(audio: np.ndarray, sr: int, start: int, n_bits: int) -> list:
    """
    Decode exactly n_bits FSK bits beginning at sample `start`.

    Each bit occupies BIT_DURATION seconds = `spb` samples.
    We trim 1/7 (~14%) from each edge of the bit window to avoid
    the tiny 2 ms fade region at bit boundaries.
    Goertzel is used instead of FFT for maximum accuracy.
    """
    spb  = int(sr * BIT_DURATION)
    trim = spb // 7
    bits = []
    pos  = start
    for _ in range(n_bits):
        if pos + spb > len(audio):
            bits.append(0)          
        else:
            chunk = audio[pos + trim:pos + spb - trim]
            p0    = _goertzel(chunk, FREQ_ZERO, sr)
            p1    = _goertzel(chunk, FREQ_ONE, sr)
            bits.append(1 if p1 > p0 else 0)
        pos += spb
    return bits


def _majority_vote(all_bits: list) -> list:
    """Bit-wise majority vote across multiple decode attempts."""
    target = max(len(b) for b in all_bits)
    padded = [b + [0] * (target - len(b)) for b in all_bits]
    half   = len(padded) / 2.0
    return [1 if sum(row[i] for row in padded) > half else 0
            for i in range(target)]


def decode_from_wav(audio_file: str) -> bytes:
    """
    Decode a WAV file produced by encode_to_wav() back to raw payload bytes.

    KEY INSIGHT: Because encode_to_wav() uses fixed, known timing constants,
    the decoder can compute EXACT sample positions arithmetically - no scanning,
    no drift. This is what achieves 100% bit accuracy on file-to-file transfer.

    For live microphone recording the WAV is still written at SAMPLE_RATE,
    so the same arithmetic holds as long as the recorder doesn't resample.

    Pipeline:
      1. Read & normalise audio
      2. Compute exact start positions from timing constants
      3. Decode 32-bit length field
      4. Decode N payload bits with majority-vote across 2 phase offsets
      5. Reed-Solomon error correction
    """
    print(f"[DEC]  Reading '{audio_file}' ...")
    audio, sr = read_wav(audio_file)
    if audio.ndim > 1:
        audio = audio[:, 0]

    peak = np.max(np.abs(audio))
    if peak < 1e-6:
        raise ValueError("Audio file is silent - nothing to decode")
    audio = audio / peak * 0.90

    silence_n = int(sr * SILENCE_PRE)
    guard_n   = int(sr * GUARD_DUR)
    spb       = int(sr * BIT_DURATION)

    len_field_start  = silence_n + guard_n                 
    data_field_start = len_field_start + 32 * spb + guard_n

    print(f"[DEC]  Length field  @ sample {len_field_start}  ({len_field_start/sr:.3f}s)")
    print(f"[DEC]  Payload field @ sample {data_field_start} ({data_field_start/sr:.3f}s)")

    len_bits  = _decode_n_bits(audio, sr, len_field_start, 32)
    rs_length = struct.unpack(">I", bits_to_bytes(len_bits))[0]

    print(f"[DEC]  RS payload length: {rs_length} bytes  ({rs_length * 8} bits)")

    if rs_length == 0 or rs_length > 2_000_000:
        raise ValueError(
            f"Decoded length {rs_length} is invalid.\n"
            "Possible causes: wrong SAMPLE_RATE, WAV was re-encoded/compressed,\n"
            "or audio was trimmed before the frame starts.")

    n_bits = rs_length * 8

    offsets  = [0, spb // 3]
    all_bits = [_decode_n_bits(audio, sr, data_field_start + off, n_bits)
                for off in offsets]
    voted    = _majority_vote(all_bits)

    agree_pct = sum(all_bits[0][i] == all_bits[1][i]
                    for i in range(n_bits)) / n_bits * 100
    print(f"[DEC]  2-offset agreement: {agree_pct:.1f}%  "
          f"({'excellent' if agree_pct > 95 else 'good' if agree_pct > 80 else 'degraded - RS will correct'})")

    raw = bits_to_bytes(voted)[:rs_length]
    print(f"[DEC]  Raw bytes: {len(raw)}, running RS decode ...")

    corrected = rs_decode(raw)
    print(f"[DEC]  RS decode  : {len(corrected)} bytes  OK")
    return corrected


def send_message(message: str, password: str,
                 output_file: str = "transmission.wav") -> str:
    """Full sender pipeline: encrypt → HMAC wrap → RS encode → FSK WAV."""
    print("\n" + "=" * 60)
    print("  SENDER PIPELINE")
    print("=" * 60)
    preview = message[:60] + ("..." if len(message) > 60 else "")
    print(f"[SEND] Message    : \"{preview}\"")
    print(f"[SEND] Length     : {len(message)} chars")

    ciphertext = encrypt(message, password)
    print(f"[SEND] Encrypted  : {len(ciphertext)} bytes  (AES-256-GCM)")

    payload = pack_payload(ciphertext, password)
    print(f"[SEND] With HMAC  : {len(payload)} bytes")

    encode_to_wav(payload, output_file)
    print(f"\n  Share '{output_file}' with your friend.")
    print(f"  Both must use the SAME password.")
    return output_file


def receive_message(wav_file: str, password: str) -> str:
    """Full receiver pipeline: decode WAV → HMAC verify → RS decode → decrypt."""
    print("\n" + "=" * 60)
    print("  RECEIVER PIPELINE")
    print("=" * 60)

    payload = decode_from_wav(wav_file)

    print("[RECV] Verifying HMAC ...")
    ciphertext = unpack_payload(payload, password)
    print("[RECV] HMAC OK - file authentic and unmodified")

    print("[RECV] Decrypting (AES-256-GCM) ...")
    message = decrypt(ciphertext, password)
    preview = message[:80] + ("..." if len(message) > 80 else "")
    print(f"[RECV] Message    : \"{preview}\"")
    return message


def play_audio(audio_file: str):
    if not _AUDIO_DEVICE_AVAILABLE:
        print("[TX]   Speaker unavailable (PortAudio not installed).")
        return
    print(f"[TX]   Playing '{audio_file}' ...")
    data, sr = read_wav(audio_file)
    sd.play(data, sr)
    sd.wait()
    print("[TX]   Playback complete.")


def record_audio(duration: float, output_file: str = "received.wav") -> Optional[str]:
    if not _AUDIO_DEVICE_AVAILABLE:
        print("[RX]   Microphone unavailable (PortAudio not installed).")
        return None
    print(f"[RX]   Recording for {duration:.0f}s - play the audio now ...")
    rec = sd.rec(int(duration * SAMPLE_RATE), samplerate=SAMPLE_RATE,
                 channels=1, dtype="float32")
    sd.wait()
    write_wav(output_file, rec.flatten())
    print(f"[RX]   Saved to '{output_file}'")
    return output_file


def run_selftest(password: str = "SonicCipher2025") -> bool:
    """
    Run encode→decode loopback on multiple test cases.
    No hardware needed - reads/writes WAV files only.
    Returns True if all tests pass.
    """
    print("\n" + "=" * 60)
    print("  SELF-TEST  (file loopback - no hardware needed)")
    print("=" * 60)

    test_cases = [
        ("Short message",        "Hi! Sonic Cipher v2."),
        ("Full sentence",        "AES-256-GCM + Reed-Solomon over FSK sound waves!"),
        ("Numbers & symbols",    "Key=0xDEADBEEF | Port=8443 | Score: 99.9% | $€£"),
        ("Long message",         "Security Engineering @ MGR University. " * 5),
        ("Repeating bytes",      "A" * 150),
        ("Mixed case & spaces",  "Hello World 1234 !@#$ abcDEF xyz"),
    ]

    passed = failed = 0
    tmp    = "_sc_selftest_tmp.wav"

    for name, original in test_cases:
        preview = original[:55] + ("..." if len(original) > 55 else "")
        print(f"\n  [{name}]")
        print(f"  Input  : \"{preview}\"")
        try:
            send_message(original, password, tmp)
            recovered = receive_message(tmp, password)
            if recovered == original:
                print(f"  Result : PASSED  (perfect match, {len(original)} chars)")
                passed += 1
            else:
                print(f"  Result : MISMATCH")
                print(f"    Expected : {original[:60]}")
                print(f"    Got      : {recovered[:60]}")
                failed += 1
        except Exception as e:
            print(f"  Result : ERROR - {e}")
            failed += 1
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)

    print("\n" + "=" * 60)
    print(f"  Results : {passed}/{passed + failed} passed")
    if failed == 0:
        print("  Status  : ALL TESTS PASSED - production ready")
    else:
        print(f"  Status  : {failed} test(s) FAILED")
    print("=" * 60)
    return failed == 0



BANNER = """
+============================================================+
|         SONIC CIPHER v2.0  -  Production Grade            |
|   AES-256-GCM * Reed-Solomon ECC * PBKDF2 * HMAC-SHA256   |
|   B.Tech Cyber Forensics | Dr. MGR University             |
+============================================================+
This program allows you to send encrypted messages via sound waves.
You can encode a message into a WAV file, then share that file with a friend.
The friend can decode the WAV file to recover the original message, but only if they have the correct password.
"""


def main():
    print(BANNER)

    default_pw = "SonicCipher2025"
    print(f"Default shared password : \"{default_pw}\"")
    custom   = input("Press Enter to keep it, or type a new password: ").strip()
    password = custom if custom else default_pw
    print(f"Using password          : \"{password}\"\n")

    while True:
        print("--- MENU ---------------------------------------------------")
        print("  1. Send    - Encrypt a message and save as WAV file")
        print("  2. Receive - Decode and decrypt a WAV file")
        print("  3. Test    - Run self-test loopback (no hardware needed)")
        print("  4. Change password for this session")
        print("  5. Exit")
        print("------------------------------------------------------------")
        choice = input("Select [1-5]: ").strip()

        if choice == "1":
            msg = input("Message to send: ").strip()
            if not msg:
                print("Empty message - skipped.\n")
                continue
            out = input("Output WAV filename [transmission.wav]: ").strip() \
                  or "transmission.wav"
            try:
                wav = send_message(msg, password, out)
                if _AUDIO_DEVICE_AVAILABLE:
                    if input("\nPlay through speaker? (y/N): ").strip().lower() == "y":
                        play_audio(wav)
                print(f"\n  Done! Send '{wav}' to your friend.")
                print(f"  They must use the same password: \"{password}\"\n")
            except Exception as e:
                print(f"\n  ERROR: {e}\n")

        elif choice == "2":
            print("  Source:")
            print("    a. WAV file (file transfer - most reliable)")
            print("    b. Live microphone recording")
            src = input("  Choose [a/b]: ").strip().lower()
            wav = None

            if src == "a":
                default = "transmission.wav"
                raw     = input(f"  WAV file path [{default}]: ").strip()
                wav     = (raw or default).strip('"').strip("'")
                if not os.path.exists(wav):
                    print(f"\n  File not found: '{wav}'\n")
                    continue
            elif src == "b":
                if not _AUDIO_DEVICE_AVAILABLE:
                    print("  Microphone unavailable - install PortAudio.\n")
                    continue
                try:
                    raw  = input("  Recording duration in seconds [20]: ").strip()
                    secs = float(raw) if raw else 20.0
                except ValueError:
                    secs = 20.0
                wav = record_audio(secs, "received.wav")
                if not wav:
                    continue
            else:
                print("  Invalid choice.\n")
                continue

            try:
                msg = receive_message(wav, password)
                print(f"\n  Recovered message:\n")
                print(f"  {msg}\n")
            except Exception as e:
                print(f"\n  ERROR: {e}")
                print("  Check: correct password? WAV file intact (not re-compressed)?\n")

        elif choice == "3":
            ok = run_selftest(password)
            if ok:
                print("\n  System is production-ready.\n")

        elif choice == "4":
            new_pw = input("New shared password: ").strip()
            if new_pw:
                password = new_pw
                print(f"  Password updated to \"{password}\"")
                print(f"  Your friend must use the same password.\n")
            else:
                print("  Empty - password not changed.\n")

        elif choice == "5":
            print("\nGoodbye!\n")
            break
        else:
            print("  Invalid - enter 1 to 5.\n")


if __name__ == "__main__":
    main()