"""Download only the five selected scenes from the official quarter-resolution archives."""
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

SCENES = ("Adirondack", "Jadeplant", "Motorcycle", "Piano", "Recycle")
BASE = "https://vision.middlebury.edu/stereo/submit3/zip/"
ARCHIVES = ("MiddEval3-data-Q.zip", "MiddEval3-GT0-Q.zip")

def download():
    for filename in ARCHIVES:
        archive = Path(filename)
        if not archive.exists():
            urlretrieve(BASE + filename, archive)
        with ZipFile(archive) as z:
            for entry in z.infolist():
                name = Path(entry.filename)
                if len(name.parts) == 4 and name.parts[:2] == ("MiddEval3", "trainingQ") and name.parts[2] in SCENES:
                    if name.name in ("im0.png", "im1.png", "calib.txt", "disp0GT.pfm", "mask0nocc.png"):
                        z.extract(entry, ".")
    print("Selected five official quarter-resolution scenes are available in MiddEval3/trainingQ.")

if __name__ == "__main__":
    download()
