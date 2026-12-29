"""
download_glade.py -- data preparation step 1 (of 7).

Run from the repo's top folder on a LOGIN node (compute nodes have no internet):
    python data_prep/download_glade.py

Downloads the GLADE+ galaxy catalogue (Dalya et al. 2022) as one large text
file, http://elysium.elte.hu/~dalyag/GLADE+.txt -> data/glade/GLADE+.txt.
If it stops, run it again: it resumes (or restarts if the server refuses).
Next: clean_glade.py (step 2) and build_completeness_data.py (step 3).

Main science limitation of this project: GLADE+ is shallow. It becomes
strongly incomplete beyond z ~ 0.1, while most O3/O4 events are further away,
so for them the catalogue holds few of the possible host galaxies and the
galaxy term carries little H0 information. See KNOWN_ISSUES.md.
"""
import os
import requests

# --------------------------------------------------
# Settings
# --------------------------------------------------

URL = "http://elysium.elte.hu/~dalyag/GLADE+.txt"

OUT_DIR = "data/glade"
OUT_FILE = os.path.join(OUT_DIR, "GLADE+.txt")

CHUNK_SIZE = 1024 * 1024  # 1 MB


# --------------------------------------------------
# Create output folder
# --------------------------------------------------

os.makedirs(OUT_DIR, exist_ok=True)

print(f"Output directory: {OUT_DIR}")
print(f"Output file:      {OUT_FILE}")


# --------------------------------------------------
# Check whether a partial download exists
# --------------------------------------------------

existing_size = (
    os.path.getsize(OUT_FILE)
    if os.path.exists(OUT_FILE)
    else 0
)

headers = {}

if existing_size > 0:
    print(
        f"Existing file found: "
        f"{existing_size / 1024**3:.2f} GB"
    )
    print("Attempting to resume download...")

    headers["Range"] = f"bytes={existing_size}-"

else:
    print("No existing file found.")
    print("Starting download...")


# --------------------------------------------------
# Download
# --------------------------------------------------

with requests.get(
    URL,
    headers=headers,
    stream=True,
    timeout=(30, 300),
) as response:

    response.raise_for_status()

    # Check whether server actually honored Range
    if existing_size > 0 and response.status_code == 200:
        print(
            "\nWARNING: Server did not honor the resume request."
        )
        print("Restarting download from the beginning.\n")

        existing_size = 0
        mode = "wb"

    else:
        mode = "ab" if existing_size > 0 else "wb"

    # Total size
    content_length = response.headers.get("Content-Length")

    if content_length:
        content_length = int(content_length)

        if mode == "ab":
            total_size = existing_size + content_length
        else:
            total_size = content_length

        print(
            f"Total size: {total_size / 1024**3:.2f} GB"
        )
    else:
        total_size = None
        print("Total size: unknown")

    downloaded = existing_size

    with open(OUT_FILE, mode) as f:

        for chunk in response.iter_content(
            chunk_size=CHUNK_SIZE
        ):

            if not chunk:
                continue

            f.write(chunk)
            downloaded += len(chunk)

            if total_size:
                percent = (
                    100 * downloaded / total_size
                )

                print(
                    f"\rDownloaded: "
                    f"{downloaded / 1024**3:.2f} GB "
                    f"({percent:.1f}%)",
                    end="",
                    flush=True,
                )

            else:
                print(
                    f"\rDownloaded: "
                    f"{downloaded / 1024**3:.2f} GB",
                    end="",
                    flush=True,
                )


print("\n")
print("Download finished!")
print(f"File: {OUT_FILE}")
print(
    f"Size: {os.path.getsize(OUT_FILE) / 1024**3:.2f} GB"
)
