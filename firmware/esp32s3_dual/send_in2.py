#!/usr/bin/env python3
"""Send one 160x160 RGB image to the manual MCUNet-in2 ESP32 scaffold."""

import argparse
import struct
import time

from PIL import Image
import serial


WIDTH = 160
HEIGHT = 160
CHANNELS = 3
HEADER = b"\xaa\xbb"


def preprocess(path: str) -> bytes:
    with Image.open(path) as image:
        rgb = image.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
        return bytes((value - 128) & 0xFF for value in rgb.tobytes())


def make_packet(data: bytes) -> bytes:
    checksum = 0
    for value in data:
        checksum ^= value
    return HEADER + data + struct.pack("<H", checksum & 0xFFFF)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--baud", type=int, default=460800)
    args = parser.parse_args()

    frame = make_packet(preprocess(args.image))
    with serial.Serial(args.port, args.baud, timeout=0.2, write_timeout=3) as port:
        port.dtr = False
        port.rts = False
        port.reset_input_buffer()
        port.write(frame)
        port.flush()
        deadline = time.monotonic() + 15
        response = bytearray()
        while time.monotonic() < deadline:
            response.extend(port.read(port.in_waiting or 1))
            if b"\n" in response:
                break
        print(response.decode("ascii", errors="replace").strip())


if __name__ == "__main__":
    main()
