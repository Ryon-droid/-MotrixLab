"""Restore the official Arena source and nested VBot resources, with provenance."""
import hashlib
import json
import tarfile
import urllib.request
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "51f5189aef359247e09d559967a5e96083bcb4f0"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    assets = ROOT / "assets"
    assets.mkdir(exist_ok=True)
    archive = assets / "official-source.tar.gz"
    if not archive.exists():
        urllib.request.urlretrieve(
            f"https://codeload.github.com/Motphys/MotrixLab/tar.gz/{COMMIT}", archive
        )
    if not (ROOT / "source/README.md").exists():
        with tarfile.open(archive) as z:
            for member in z.getmembers():
                relative = Path(member.name).parts[1:]
                if not relative or ".." in relative:
                    continue
                member.name = str(Path(*relative))
                z.extract(member, ROOT / "source")
    starter = assets / "starter_kit.zip"
    if not starter.exists():
        urllib.request.urlretrieve(
            "https://dist.bj.bcebos.com/motphys-arena/starter_kit.zip", starter
        )
    if not (assets / "vbot_official/vbot/xmls/scene_section011.xml").exists():
        with zipfile.ZipFile(starter) as z:
            nav = next(n for n in z.namelist() if n.endswith("/navigation2.zip") and "__MACOSX" not in n)
            import io
            with zipfile.ZipFile(io.BytesIO(z.read(nav))) as n:
                vbot = next(k for k in n.namelist() if k.endswith("/navigation_vbot.zip"))
                with zipfile.ZipFile(io.BytesIO(n.read(vbot))) as v:
                    v.extractall(assets / "vbot_official")
    xml_dir = assets / "vbot_official/vbot/xmls"
    collision = ET.parse(xml_dir / "0126_C_section01.xml")
    names = []
    for i, geom in enumerate(collision.findall("./worldbody//geom")):
        if not geom.get("name"):
            geom.set("name", f"week8_ground_{i:02d}")
        names.append("C_" + geom.get("name"))
    collision.write(xml_dir / "week8_collision.xml", encoding="unicode")
    scene = (xml_dir / "scene_section011.xml").read_text()
    (xml_dir / "scene_week8.xml").write_text(scene.replace('file="0126_C_section01.xml"', 'file="week8_collision.xml"'))
    replay = (xml_dir / "scene_week8.xml").read_text().replace(
        "<worldbody>", '<worldbody><camera name="week8_overview" pos="0 -5 12" xyaxes="1 0 0 0 0.837 0.547" fovy="60"/>'
    )
    (xml_dir / "scene_week8_replay.xml").write_text(replay)
    # An extra camera changes only rendering. The original robot file is preserved.
    robot = (xml_dir / "vbot.xml").read_text()
    marker = '<body name="base" pos="0 0 0.462" childclass="vita">'
    assert marker in robot
    robot = robot.replace(marker, marker + '\n<camera name="week8_close" pos="1.6 -2.0 1.3" fovy="42"/>')
    (xml_dir / "vbot_week8_camera.xml").write_text(robot)
    (xml_dir / "scene_week8_presentation.xml").write_text(replay.replace('file="vbot.xml"', 'file="vbot_week8_camera.xml"'))
    (ROOT / "evidence/collision_names.json").write_text(json.dumps(names, indent=2))
    manifest = {
        "repository": "https://github.com/Motphys/MotrixLab",
        "branch": "MotrixArena-S1",
        "commit": COMMIT,
        "source_sha256": sha(archive),
        "starter_kit_url": "https://dist.bj.bcebos.com/motphys-arena/starter_kit.zip",
        "starter_kit_sha256": sha(starter),
        "vbot_origin": "starter_kit.zip → navigation2.zip → navigation/vbot_0218/navigation_vbot.zip",
        "arena_scene": "vbot/xmls/scene_section011.xml",
        "local_scene_overlay": "scene_week8.xml names previously unnamed ground geoms; physical properties are unchanged",
        "note": "Official example reward is a zero placeholder; local task code implements training rewards. Bundled example checkpoints are not used as our own training results.",
    }
    (ROOT / "evidence/source_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
