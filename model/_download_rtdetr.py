import urllib.request, os, sys

# Try multiple mirrors for rtdetr-l.pt
urls = [
    # Official GitHub release
    "https://github.com/ultralytics/assets/releases/download/v8.3.0/rtdetr-l.pt",
    # HuggingFace
    "https://huggingface.co/ultralytics/rtdetr-l/resolve/main/rtdetr-l.pt",
    # Various mirrors
    "https://ghproxy.net/https://github.com/ultralytics/assets/releases/download/v8.3.0/rtdetr-l.pt",
    "https://ghproxy.com/https://github.com/ultralytics/assets/releases/download/v8.3.0/rtdetr-l.pt",
    "https://github.moeyy.xyz/https://github.com/ultralytics/assets/releases/download/v8.3.0/rtdetr-l.pt",
    "https://mirror.ghproxy.com/https://github.com/ultralytics/assets/releases/download/v8.3.0/rtdetr-l.pt",
]

dest = os.path.join(os.path.expanduser("~"), ".cache", "ultralytics", "rtdetr-l.pt")
os.makedirs(os.path.dirname(dest), exist_ok=True)

for url in urls:
    print(f"Trying: {url}")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        resp = urllib.request.urlopen(req, timeout=30)
        total = int(resp.headers.get("Content-Length", 0))
        print(f"  OK! Size: {total/1024/1024:.1f} MB")
        
        downloaded = 0
        with open(dest + ".tmp", "wb") as f:
            while True:
                chunk = resp.read(8192)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded / total * 100
                    print(f"  Progress: {downloaded/1024/1024:.1f}/{total/1024/1024:.1f} MB ({pct:.0f}%)", end="\r")
        os.rename(dest + ".tmp", dest)
        print(f"\n  Saved to: {dest}")
        print(f"  File size: {os.path.getsize(dest)/1024/1024:.1f} MB")
        sys.exit(0)
    except Exception as e:
        print(f"  FAIL: {type(e).__name__}: {e}")

print("\nAll mirrors failed. Please download rtdetr-l.pt manually.")
print(f"Target path: {dest}")
sys.exit(1)
