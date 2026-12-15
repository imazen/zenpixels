"""Generate binary32 weight bits for the nearly equal ISO 21496-1 headrooms."""
from fractions import Fraction
import struct


def from_bits(bits):
    return struct.unpack(">f", struct.pack(">I", bits))[0]


def to_bits(value):
    return struct.unpack(">I", struct.pack(">f", value))[0]


def nearest_f32(value):
    sign = 0x80000000 if value < 0 else 0
    value = abs(value)
    guess = to_bits(float(value))
    # Evaluate the exact error around the binary64 seed, breaking ties to even.
    best = min(
        range(guess - 1, guess + 2),
        key=lambda bits: (abs(Fraction(from_bits(bits)) - value), bits & 1),
    )
    return best | sign


cases = (
    (0x3F800001, Fraction(2147483905, 2147483649), Fraction(2155872512, 2155872255)),
    (0x3F7FFFFF, Fraction(4278189824, 4278190079), Fraction(4278189826, 4278190081)),
)
for display, low, high in cases:
    target = Fraction(from_bits(display))
    assert low < target < high
    forward = (target - low) / (high - low)
    reverse = (target - high) / (high - low)
    print(f"{display:#010x}: {nearest_f32(forward):#010x}, {nearest_f32(reverse):#010x}")
