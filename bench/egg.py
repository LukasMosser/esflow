"""SINTEF MRST mirror of Jansen et al., Egg v2. Read data files directly from the pinned ZIP."""

from array import array
from hashlib import sha256
from math import exp, isfinite, log
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

URL = "https://www.sintef.no/globalassets/project/mrst/egg.zip"
SHA = "72302d7bd0e0dfa134c95f3b56624224b6f009f8d2c417a20e058fa4697e320a"
FOLDER = "Egg_Model_Data_Files_v2/"
CACHE = Path(__file__).resolve().parents[1] / ".data/mrst-egg.zip"


def fetch():
    if not CACHE.exists():
        with urlopen(URL, timeout=120) as response:
            data = response.read(70000000)
        if sha256(data).hexdigest() != SHA:
            raise ValueError("MRST archive differs from pinned release")
        CACHE.parent.mkdir(exist_ok=True)
        CACHE.write_bytes(data)
    return load()


def load():
    if sha256(CACHE.read_bytes()).hexdigest() != SHA:
        raise ValueError("unverified Egg ZIP")
    return ZipFile(CACHE)


class Published:
    """Absolute log Kx; each member retains its own vertical to horizontal ratio."""

    def __init__(self, folder, prefix):
        self.prior = []
        self.ratios = []
        self.ids = {}
        with load() as z:
            for f in ("ACTIVE.INC", "mDARCY.INC", "SCHEDULE_NEW.INC"):
                if z.read(FOLDER + "Eclipse/" + f) != (folder / f).read_bytes():
                    raise ValueError(f)
            original = z.read(FOLDER + "Eclipse/Egg_Model_ECL.DATA").decode("latin1")
            comp = original.split("\nCOMPDAT")[1].split("\n/")[0]
            if len([ln for ln in comp.splitlines() if ln.split()[1:4] == ["2*", "1", "7"]]) != 12:
                raise ValueError("unexpected standard completions")
            standard = z.read(FOLDER + "Eclipse/mDARCY.INC").decode().split("/")[0].split()[1:]
            self.truth = list(map(log, map(float, standard)))
            if len(self.truth) != 25200:
                raise ValueError("wrong standard permeability")
            name = "Permeability_Realizations/"
            for i in range(1, 101):
                key = f"PERM{i}_ECL.INC"
                buf = z.read(FOLDER + name + key)
                self.ids[key] = sha256(buf).hexdigest()
                sections = buf.decode("ascii").strip().rstrip("/").split("/")
                # Member 54 supplies Kx and two deck edits instead of full Ky and Kz arrays.
                derived = i == 54
                if derived:
                    if (
                        " ".join(buf.decode().split("/", 1)[1].split())
                        != "COPY PERMX PERMY / PERMX PERMZ / / MULTIPLY PERMZ 0.1 1 60 1 60 1 7/ /"
                    ):
                        raise ValueError("unexpected edits in member 54")
                    sections = sections[:1]
                axes = []
                for component, section in zip(
                    ("PERMX",) if derived else ("PERMX", "PERMY", "PERMZ"), sections, strict=True
                ):
                    header, *raw = section.split()
                    a = array("d", map(float, raw))
                    if (
                        header != component
                        or len(a) != 25200
                        or not all(isfinite(x) and x > 0 for x in a)
                    ):
                        raise ValueError((key, header, len(a)))
                    axes.append(a)
                if derived:
                    axes.extend([axes[0], array("d", (0.1 * v for v in axes[0]))])
                x, y, v = axes
                if x != y:
                    raise ValueError("horizontal anisotropy")
                self.ratios.append(array("d", (a / b for a, b in zip(v, x))))
                self.prior.append(list(map(log, x)))
        if len({tuple(v) for v in [*self.prior, self.truth]}) != 101:
            raise ValueError("duplicate geology")
        self.head = prefix.split("\nPERMX\n", 1)[0]
        self.tail = "\nPROPS\n" + prefix.split("\nPROPS\n", 1)[1]
        # Restore the standard Eclipse completions across all 7 layers.
        self.tail = self.tail.replace(" 4 7 'OPEN'", " 1 7 'OPEN'").replace(
            " 1 3 'OPEN'", " 1 7 'OPEN'"
        )
        if self.tail.count(" 1 7 'OPEN'") != 12:
            raise ValueError("wrong completion layout")

    def render(self, i, logk, truth):
        k = list(map(exp, logk))
        ratio = [0.1] * 25200 if truth else self.ratios[i]
        horizontal = " ".join(map(str, k))
        vertical = " ".join(str(a * b) for a, b in zip(k, ratio, strict=True))
        return (
            self.head
            + "\nPERMX\n"
            + horizontal
            + " /\nCOPY\n PERMX PERMY /\n/\nPERMZ\n"
            + vertical
            + " /\n"
            + self.tail
        )


if __name__ == "__main__":
    with fetch() as archive:
        print("Verified", SHA)
