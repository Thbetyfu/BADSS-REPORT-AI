
import hashlib, sys, pathlib
def sha256sum(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            h.update(chunk)
    return h.hexdigest()
def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/verify_hash.py <file>")
        sys.exit(1)
    p = pathlib.Path(sys.argv[1])
    digest = sha256sum(p)
    out = pathlib.Path('../artifacts') / 'SHA256SUMS.txt'
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w') as f:
        f.write(f"{digest}  {p.name}\n")
    print(f"SHA256: {digest}\nSaved to {out}")
if __name__ == "__main__":
    main()
