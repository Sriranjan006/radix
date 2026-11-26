# Run from the repository root:  python tests/rng_crosscheck.py
import sys, os, hashlib, random
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python_reference"))
import code as B   # the ORIGINAL, unmodified code.py
def fnv(v):
    h = 1469598103934665603
    for x in v:
        for b in range(8):
            h ^= (x >> (8 * b)) & 0xff
            h = (h * 1099511628211) % (1 << 64)
    return h
print("sha512", hashlib.sha512(b"12345-500000-0-255-random").hexdigest()[:16])
R = [(0,255),(0,100000),(0,1000000),(100000,1000000)]
for n in (1000, 10000, 500000):
    for lo, hi in R:
        for p in B.PATTERNS:
            v = B.make_input(n, lo, hi, p, B.config_rng(n, lo, hi, p))
            print("input", n, lo, hi, p, fnv(v), v[0], v[-1])
o = random.Random(B.ORDER_SEED)
SH = {"Radix 1-bit":"R1","Radix 2-bit":"R2","Radix 3-bit":"R3","Compartment 1-bit":"C1","Compartment 2-bit":"C2","Compartment 3-bit":"C3","Quick Sort":"QS","Merge Sort":"MS","Python sorted":"PS"}
for _ in range(5):
    a = B.ALGORITHMS[:]; o.shuffle(a)
    print("order", *[SH[x[0]] for x in a])
q = random.Random(B.QUICKSORT_SEED)
print("pivots", *[q.randint(0, 99999 + i) for i in range(12)])
t = random.Random(999)
print("testcase", t.randint(0, 500), t.randint(0, 1000000))
