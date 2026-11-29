"""Compare Scenario 34 GPS membership across the twelve official 2022 challenge ZIPs."""

import csv
import hashlib
import io
import json
import re
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import PurePosixPath
from tempfile import TemporaryFile
from urllib.request import Request, urlopen
from zipfile import ZipFile

from .challenge_test import MANIFEST_SHA256

BASE = "https://dl.dropboxusercontent.com/s/"
# Links from the DeepSense 2022 challenge data portal, in development, adaptation, test order.
RELEASES = {
    "development": {
        "image": "7ey7bicwbzxsbkh/Image_Position.zip",
        "lidar": "i01hhy514zfql57/LiDAR_Position.zip",
        "radar": "3ppcx8bspxfrmx0/Radar_Position.zip",
        "multimodal": "vu5xd16fvjyj2gu/Multi_Modal.zip",
    },
    "adaptation": {
        "image": "xjjvenau1otwinl/Adaptation_dataset_image_position.zip",
        "lidar": "g0fr08xspqcfd29/Adaptation_dataset_lidar_position.zip",
        "radar": "iras7vt9z3mdvnc/Adaptation_dataset_radar_position.zip",
        "multimodal": "st8lalksr3unbtu/Adaptation_dataset_multi_modal.zip",
    },
    "test": {
        "image": "6seytammjenn7oh/Image_Position_Test.zip",
        "lidar": "wx9yywsgu3hl8qb/LiDAR_Position_Test.zip",
        "radar": "omofqnqnm6stcck/Radar_Position_Test.zip",
        "multimodal": "fh2zeuzy63mnyz1/Multi_Modal_Test.zip",
    },
}
GPS_FILE = re.compile(r"(?:[^/]+/)?scenario34/unit2/GPS_data/(GPS_location_\d+\.txt)")
MANIFEST_FILE = re.compile(r"[^/]+/ml_challenge_[^/]+\.csv")


def fetch_range(url, bounds):
    request = Request(url + "?meta_only_v2=" + bounds, headers={
        "Range": "bytes=" + bounds, "Accept-Encoding": "identity",
    })
    with urlopen(request, timeout=75) as response:
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
        if response.status != 206 or match is None:
            raise ValueError(f"Archive does not support exact byte ranges: {url}")
        start, end, size = map(int, match.groups())
        expected = f"{start}-{end}"
        if bounds.startswith("-"):
            expected = f"-{size - start}" if end == size - 1 else ""
        if bounds != expected:
            raise ValueError(f"Requested {bounds}; server returned {match[0]}")
        data = response.read(end - start + 2)
    if len(data) != end - start + 1:
        raise ValueError("Incomplete range")
    return data, size


def directory(url):
    # Start with precisely the ZIP end record. A wider suffix could include a sensor member.
    footer, size = fetch_range(url, "-22")
    sig, _, _, _, count, length, offset, comment = struct.unpack("<4s4H2IH", footer)
    if sig != b"PK\x05\x06" or comment:
        raise ValueError("Expected the challenge ZIP footer without comment")
    tail = footer
    if offset == 0xFFFFFFFF or length == 0xFFFFFFFF or count == 65535:
        locator, _ = fetch_range(url, f"{size - 42}-{size - 23}")
        signature, _, start, _ = struct.unpack("<4sIQI", locator)
        if signature != b"PK\x06\x07":
            raise ValueError("Missing ZIP64 locator")
        extension, _ = fetch_range(url, f"{start}-{size - 23}")
        header = struct.unpack_from("<4sQ2H2I4Q", extension)
        if header[0] != b"PK\x06\x06":
            raise ValueError("Missing ZIP64 directory record")
        length, offset = header[-2:]
        tail = extension + footer
    central, _ = fetch_range(url, f"{offset}-{offset + length - 1}")
    return offset, central, tail


def metadata(release):
    split, modality, source = release
    url = BASE + source
    offset, central, tail = directory(url)
    # Only the central directory and the standard path manifest are materialized.
    with TemporaryFile() as sparse:
        sparse.seek(offset)
        sparse.write(central + tail)
        sparse.flush()
        with ZipFile(sparse) as archive:
            members = sorted(archive.infolist(), key=lambda member: member.header_offset)
            manifest_indices = [i for i, m in enumerate(members) if MANIFEST_FILE.fullmatch(m.filename)]
            if len(manifest_indices) != 1:
                raise ValueError(f"Expected one challenge window manifest in {source}")
            i = manifest_indices[0]
            manifest = members[i]
            stop = members[i + 1].header_offset if i + 1 < len(members) else offset
            payload, _ = fetch_range(url, f"{manifest.header_offset}-{stop - 1}")
            sparse.seek(manifest.header_offset)
            sparse.write(payload)
            sparse.flush()
            contents = archive.read(manifest)
            gps = {}
            for member in members:
                match = GPS_FILE.fullmatch(member.filename)
                if match:
                    if match[1] in gps:
                        raise ValueError("Repeated GPS member")
                    gps[match[1]] = (member.CRC, member.file_size)

    # Development/adaptation indices also contain outcomes. Project only three input paths.
    rows = csv.reader(io.StringIO(contents.decode("utf-8-sig")))
    header = next(rows)
    final_slot = next(c for c in header if re.fullmatch(r"unit1_(?:radar|rgb|lidar)_5", c))
    indices = [header.index(c) for c in (final_slot, "unit2_loc_1", "unit2_loc_2")]
    triples = set()
    for row in rows:
        paths = [PurePosixPath(row[j]) for j in indices]
        if paths[0].parts[0] != "scenario34":
            continue
        if any(path.parts[0] != "scenario34" for path in paths):
            raise ValueError("Window contains mismatched scenarios")
        triple = tuple(int(path.stem.rsplit("_", 1)[-1]) for path in paths)
        if triple in triples:
            raise ValueError("Repeated GPS/target triple")
        triples.add(triple)
    entry = {"split": split, "modality": modality, "source": url,
             "directory_sha256": hashlib.sha256(central).hexdigest(),
             "manifest": manifest.filename, "manifest_sha256": hashlib.sha256(contents).hexdigest(),
             "manifest_columns": header}
    return entry, triples, gps


def audit():
    releases = [(split, modality, source) for split, variants in RELEASES.items()
                for modality, source in variants.items()]
    with ThreadPoolExecutor(max_workers=4) as workers:
        fetched = list(workers.map(metadata, releases))
    reference, test_triples, test_gps = next(item for item in fetched if
                                             item[0]["split"] == "test" and item[0]["modality"] == "radar")
    if reference["manifest_sha256"] != MANIFEST_SHA256 or len(test_triples) != 131 or len(test_gps) != 262:
        raise ValueError("Reference challenge test release differs from the archived inventory")
    target_ids = {triple[0] for triple in test_triples}
    report = []
    for entry, triples, gps in fetched:
        ids = {triple[0] for triple in triples}
        same_gps = sum(gps.get(name) == fingerprint for name, fingerprint in test_gps.items())
        entry.update(target_count=len(ids), test_target_ids_present=len(ids & target_ids),
                     test_target_and_gps_triples_present=len(triples & test_triples), gps_member_count=len(gps),
                     test_gps_names_present=len(gps.keys() & test_gps.keys()), test_gps_matching_crc_and_size=same_gps)
        report.append(entry)
    return report


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
