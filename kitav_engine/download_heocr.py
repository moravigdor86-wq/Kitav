#!/usr/bin/env python3
"""Resumable, SHA-256-verified downloader for the HeOCR wheel.

On Windows, uses the built-in curl.exe with Schannel so HTTPS certificates are
validated by the Windows trust store. Other platforms use urllib. A partial
download is kept as <output>.part and resumed with HTTP Range.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import time
import tempfile
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

CHUNK_SIZE = 1024 * 1024
USER_AGENT = "KitavInstaller"  # urllib fallback only; Windows curl uses its verified default User-Agent.


def log(message: str) -> None:
    print(message, flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(CHUNK_SIZE)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def quarantine(path: Path, label: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    destination = path.with_name(f"{path.name}.{label}_{stamp}")
    counter = 1
    while destination.exists():
        destination = path.with_name(f"{path.name}.{label}_{stamp}_{counter}")
        counter += 1
    path.replace(destination)
    log(f"Kept the previous file as: {destination.name}")
    return destination


def parse_content_range(value: str | None) -> tuple[int, int, int | None] | None:
    if not value:
        return None
    match = re.fullmatch(r"bytes\s+(\d+)-(\d+)/(\d+|\*)", value.strip(), re.IGNORECASE)
    if not match:
        return None
    start = int(match.group(1))
    end = int(match.group(2))
    total = None if match.group(3) == "*" else int(match.group(3))
    return start, end, total


def verify_existing(output: Path, expected_sha256: str | None, min_bytes: int = 1, label: str = "file") -> bool:
    if not output.exists():
        return False
    size = output.stat().st_size
    if expected_sha256:
        actual = sha256_file(output)
        if actual.lower() == expected_sha256.lower():
            log(f"A complete, SHA-256-verified {label} already exists. Download skipped.")
            return True
        quarantine(output, "invalid")
        log(f"The existing {label} did not match the expected SHA-256; a fresh download will be made.")
        return False
    if size >= min_bytes:
        log(f"A complete {label} already exists ({size:,} bytes). Download skipped; the caller will validate its contents.")
        return True
    quarantine(output, "too_small")
    log(f"The existing {label} was smaller than {min_bytes:,} bytes; a fresh download will be made.")
    return False


def verify_and_finish(partial: Path, output: Path, expected_sha256: str | None, min_bytes: int = 1, label: str = "file") -> bool:
    size = partial.stat().st_size if partial.exists() else 0
    if size < min_bytes:
        quarantine(partial, "too_small")
        log(f"The downloaded {label} was too small ({size:,} bytes; expected at least {min_bytes:,}).")
        return False
    if expected_sha256:
        actual = sha256_file(partial)
        if actual.lower() != expected_sha256.lower():
            quarantine(partial, "hash_mismatch")
            log(f"The completed {label} failed SHA-256 verification. The invalid file was preserved for diagnosis.")
            return False
    output.parent.mkdir(parents=True, exist_ok=True)
    os.replace(partial, output)
    if expected_sha256:
        log(f"SHA-256 verified. {label} is ready.")
    else:
        log(f"Download finished ({size:,} bytes). {label} was saved for application-level validation.")
    return True



def is_schannel_curl(curl_exe: str) -> bool:
    """Return True only when curl explicitly reports the Windows Schannel TLS backend."""
    try:
        completed = subprocess.run(
            [curl_exe, "--version"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return completed.returncode == 0 and "schannel" in (completed.stdout + completed.stderr).lower()


def find_windows_schannel_curl() -> str | None:
    """Find Microsoft's/Windows curl.exe, requiring Schannel and native Windows trust."""
    if os.name != "nt":
        return None
    candidates: list[str] = []
    system_root = os.environ.get("SystemRoot", r"C:\Windows")
    system_curl = Path(system_root) / "System32" / "curl.exe"
    if system_curl.is_file():
        candidates.append(str(system_curl))
    for name in ("curl.exe", "curl"):
        found = shutil.which(name)
        if found and found not in candidates:
            candidates.append(found)
    for candidate in candidates:
        if is_schannel_curl(candidate):
            return candidate
    return None



def probe_curl_remote_size(url: str, curl_exe: str) -> int | None:
    """Probe the remote object's size with a one-byte Range request and verified curl TLS."""
    header_path: Path | None = None
    try:
        fd, name = tempfile.mkstemp(prefix="kitav-range-probe-", suffix=".headers")
        os.close(fd)
        header_path = Path(name)
        command = [
            curl_exe, "--silent", "--show-error", "--location", "--fail",
            "--connect-timeout", "30", "--range", "0-0", "--max-filesize", "1024",
            "--dump-header", str(header_path), "--output", os.devnull, url,
        ]
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
        if result.returncode not in (0, 63):
            return None
        raw = header_path.read_text(encoding="iso-8859-1", errors="replace") if header_path.exists() else ""
        content_ranges = re.findall(r"(?im)^Content-Range:\s*bytes\s+\d+-\d+/(\d+)\s*$", raw)
        if content_ranges:
            return int(content_ranges[-1])
        content_lengths = re.findall(r"(?im)^Content-Length:\s*(\d+)\s*$", raw)
        if content_lengths:
            return int(content_lengths[-1])
        return None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None
    finally:
        if header_path is not None:
            try:
                header_path.unlink(missing_ok=True)
            except OSError:
                pass

def download_with_curl(
    url: str,
    output: Path,
    expected_sha256: str | None,
    curl_exe: str,
    attempts: int,
    retry_delay: int,
    min_bytes: int = 1,
    label: str = "file",
) -> int:
    """Download via Windows curl/Schannel, preserving and resuming the .part file.

    Schannel validates HTTPS certificates against the Windows certificate stores.
    No insecure/skip-verification option is ever passed to curl.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + ".part")
    if verify_existing(output, expected_sha256, min_bytes, label):
        return 0

    # A previously complete partial file can be accepted without making another request.
    if partial.exists() and partial.stat().st_size >= min_bytes and expected_sha256 and sha256_file(partial).lower() == expected_sha256.lower():
        output.parent.mkdir(parents=True, exist_ok=True)
        os.replace(partial, output)
        log(f"The saved {label} was already complete and passed SHA-256 verification.")
        return 0

    for attempt in range(1, attempts + 1):
        offset = partial.stat().st_size if partial.exists() else 0
        log(
            f"Attempt {attempt}/{attempts}: Windows native TLS download using {Path(curl_exe).name}. "
            + (f"Resuming at byte {offset:,}." if offset else "Starting from byte zero.")
        )
        # Keep the command deliberately close to the exact curl invocation
        # confirmed working by the user through NetFree. In particular, do not
        # send a custom User-Agent or extra Accept-Encoding header: some
        # filtering gateways handle the default curl request differently.
        # Verbose diagnostics are captured and copied into install_python.log.
        command = [
            curl_exe,
            "--verbose",
            "--location",
            "--fail",
            "--show-error",
            "--connect-timeout",
            "30",
        ]
        if offset > 0:
            # curl's -C - sends HTTP Range and appends only if the server accepts it.
            command.extend(["--continue-at", "-"])
        command.extend([
            "--output",
            str(partial),
            "--write-out",
            "\nKITAV_HTTP=%{http_code} TLS_VERIFY=%{ssl_verify_result} DOWNLOADED=%{size_download}\n",
            url,
        ])

        try:
            completed = subprocess.run(
                command,
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            return_code = completed.returncode
            # Preserve the detailed TLS/HTTP diagnostic in the install log.
            for line in (completed.stderr or "").splitlines():
                log("curl: " + line)
            for line in (completed.stdout or "").splitlines():
                log(line)
        except OSError as exc:
            log(f"Could not start Windows curl: {type(exc).__name__}: {exc}")
            return 3

        if return_code == 0:
            if not partial.exists():
                log("curl reported success but did not create the partial wheel file.")
                return 1
            if verify_and_finish(partial, output, expected_sha256, min_bytes, label):
                return 0
            if attempt >= attempts:
                log("The downloaded file failed SHA-256 verification after all attempts.")
                return 1
        elif return_code == 33 and offset > 0:
            # If an unpinned binary finished downloading just before a process interruption,
            # curl may receive HTTP 416 because the saved .part already equals the remote size.
            # A one-byte, TLS-verified Range probe distinguishes this from a server that rejects Range.
            if not expected_sha256:
                remote_size = probe_curl_remote_size(url, curl_exe)
                if remote_size is not None and remote_size == offset and offset >= min_bytes:
                    os.replace(partial, output)
                    log(f"The saved {label} already matches the remote file size ({offset:,} bytes). It was promoted for application-level validation.")
                    return 0
                if remote_size is not None and offset > remote_size:
                    quarantine(partial, "oversized")
                    log("The saved partial file was larger than the remote object. It was preserved under an .oversized name; a fresh download will start.")
                    if attempt < attempts:
                        continue
            log(
                "The server refused the HTTP Range resume request (curl exit 33), or the saved partial file is not complete. "
                "The .part file was kept unchanged; it was not overwritten."
            )
            return 2
        elif return_code == 60:
            log(
                "Windows Schannel could not validate the HTTPS certificate (curl exit 60). "
                "The complete curl diagnostic above has been saved to install_python.log. "
                "Certificate verification remains enabled; the installer will not bypass it."
            )
            return 3
        else:
            saved = partial.stat().st_size if partial.exists() else 0
            log(f"Windows curl ended with exit code {return_code}; saved bytes: {saved:,}.")

        saved = partial.stat().st_size if partial.exists() else 0
        if saved:
            log(f"Saved partial data: {saved:,} bytes. The next attempt will resume from this position.")
        if attempt < attempts:
            log(f"Waiting {retry_delay} seconds before retrying from the saved position...")
            time.sleep(retry_delay)

    log(f"Download did not finish. The .part file for {label} was preserved. Run install_kitav.bat again to resume.")
    return 1

def download(url: str, output: Path, expected_sha256: str | None, attempts: int, retry_delay: int, min_bytes: int = 1, label: str = "file") -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + ".part")

    if verify_existing(output, expected_sha256, min_bytes, label):
        return 0

    if os.name == "nt":
        curl_exe = find_windows_schannel_curl()
        if not curl_exe:
            log("A Windows curl.exe using the Schannel TLS backend was not found.")
            log("This downloader requires Windows native certificate validation for this network. Verify that the Windows 10/11 system curl.exe is available.")
            return 3
        log("Using Windows Schannel certificate validation. HTTPS certificate checks remain enabled.")
        return download_with_curl(url, output, expected_sha256, curl_exe, attempts, retry_delay, min_bytes, label)

    for attempt in range(1, attempts + 1):
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"User-Agent": USER_AGENT, "Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
            log(f"Attempt {attempt}/{attempts}: resuming at byte {offset:,} ({offset / 1024 / 1024:.1f} MiB already saved).")
        else:
            log(f"Attempt {attempt}/{attempts}: starting the HeOCR download.")

        request = urllib.request.Request(url, headers=headers, method="GET")
        total_size: int | None = None
        bytes_this_attempt = 0

        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                status = getattr(response, "status", response.getcode())
                if offset:
                    if status != 206:
                        raise RuntimeError(
                            "The server did not accept the resume request (HTTP status "
                            f"{status}). The saved .part file was kept unchanged; it will not be overwritten."
                        )
                    content_range = parse_content_range(response.headers.get("Content-Range"))
                    if content_range is None or content_range[0] != offset:
                        raise RuntimeError(
                            "The server returned an invalid Content-Range for the saved partial file. "
                            "The partial file was preserved."
                        )
                    total_size = content_range[2]
                    mode = "ab"
                else:
                    if status not in (200, 206):
                        raise RuntimeError(f"Unexpected HTTP status {status} while downloading HeOCR.")
                    if status == 206:
                        content_range = parse_content_range(response.headers.get("Content-Range"))
                        if content_range is None or content_range[0] != 0:
                            raise RuntimeError("The server returned an invalid initial Content-Range.")
                        total_size = content_range[2]
                    else:
                        raw_length = response.headers.get("Content-Length")
                        total_size = int(raw_length) if raw_length and raw_length.isdigit() else None
                    mode = "wb"

                with partial.open(mode) as destination:
                    while True:
                        block = response.read(CHUNK_SIZE)
                        if not block:
                            break
                        destination.write(block)
                        destination.flush()
                        os.fsync(destination.fileno())
                        bytes_this_attempt += len(block)
                        current_size = offset + bytes_this_attempt
                        if total_size:
                            percent = min(100.0, current_size * 100.0 / total_size)
                            log(f"Progress: {current_size:,}/{total_size:,} bytes ({percent:.1f}%).")
                        elif bytes_this_attempt % (5 * CHUNK_SIZE) < CHUNK_SIZE:
                            log(f"Downloaded so far: {current_size / 1024 / 1024:.1f} MiB.")

            final_size = partial.stat().st_size if partial.exists() else 0
            if total_size is not None and final_size != total_size:
                raise ConnectionError(
                    f"The connection ended early: saved {final_size:,} of {total_size:,} bytes. "
                    "The partial file is safe and will be resumed."
                )

            if verify_and_finish(partial, output, expected_sha256, min_bytes, label):
                return 0
            # A full file with a bad hash is quarantined. A new attempt starts from zero.
            if attempt < attempts:
                time.sleep(retry_delay)
                continue
            raise RuntimeError("HeOCR download completed, but SHA-256 verification failed after retries.")

        except urllib.error.HTTPError as exc:
            # A 416 can mean the saved file is already complete. Verify it before doing anything else.
            if exc.code == 416 and partial.exists():
                content_range = exc.headers.get("Content-Range", "")
                match = re.fullmatch(r"bytes \*/(\d+)", content_range.strip())
                if match and partial.stat().st_size == int(match.group(1)):
                    if verify_and_finish(partial, output, expected_sha256, min_bytes, label):
                        return 0
                elif match and partial.stat().st_size > int(match.group(1)):
                    quarantine(partial, "oversized")
                    log("The saved partial file was larger than the server's file; restarting safely.")
                else:
                    log(f"HTTP 416 while resuming; saved bytes: {partial.stat().st_size:,}.")
            else:
                log(f"HTTP error on attempt {attempt}: {exc.code} {exc.reason}.")
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            log(f"Connection interrupted on attempt {attempt}: {exc}.")
        except RuntimeError as exc:
            # Do not retry protocol/range errors blindly; keep the partial file for diagnosis.
            log(f"Download stopped: {exc}")
            return 2
        except Exception as exc:  # retain partial bytes for unexpected network/read failures
            log(f"Unexpected download interruption on attempt {attempt}: {type(exc).__name__}: {exc}.")

        saved = partial.stat().st_size if partial.exists() else 0
        if saved:
            log(f"Saved partial data: {saved:,} bytes. It will be resumed, not downloaded again.")
        if attempt < attempts:
            log(f"Waiting {retry_delay} seconds before retrying from the saved position...")
            time.sleep(retry_delay)

    log("Download did not finish. The .part file was preserved. Run install_kitav.bat again to resume from the saved byte position.")
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Download a file with HTTP Range resume support and optional SHA-256 verification.")
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sha256", default="", help="Expected SHA-256; omit only when the caller validates the downloaded file itself.")
    parser.add_argument("--min-bytes", type=int, default=1)
    parser.add_argument("--label", default="file")
    parser.add_argument("--attempts", type=int, default=6)
    parser.add_argument("--retry-delay", type=int, default=8)
    args = parser.parse_args()
    if args.sha256 and not re.fullmatch(r"[0-9a-fA-F]{64}", args.sha256):
        parser.error("--sha256 must contain exactly 64 hexadecimal characters")
    if args.attempts < 1 or args.retry_delay < 0 or args.min_bytes < 1:
        parser.error("--attempts and --min-bytes must be positive; --retry-delay cannot be negative")
    return download(args.url, Path(args.output), args.sha256.lower() or None, args.attempts, args.retry_delay, args.min_bytes, args.label)


if __name__ == "__main__":
    raise SystemExit(main())
