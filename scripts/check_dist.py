"""Check release archives and metadata without installing the project."""

import configparser
import sys
import tarfile
import zipfile
from email.parser import Parser
from pathlib import Path, PurePosixPath


def check_metadata(text: str) -> None:
    metadata = Parser().parsestr(text)
    assert metadata["Name"] == "ollama-speedtest"
    assert metadata["License-Expression"] == "MIT"
    assert "LICENSE" in metadata.get_all("License-File", [])
    assert metadata["Description-Content-Type"] == "text/markdown"
    assert "# Ollama Speedtest" in metadata.get_payload()
    assert "https://raw.githubusercontent.com/" in metadata.get_payload()
    urls = metadata.get_all("Project-URL", [])
    assert any(url.startswith("Repository, ") for url in urls)
    assert any(url.startswith("Issues, ") for url in urls)


def main() -> None:
    directory = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("dist")
    wheel, = directory.glob("*.whl")
    source, = directory.glob("*.tar.gz")
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        assert "ollama_speedtest/__init__.py" in names
        assert "ollama_speedtest/tui.py" in names
        assert any(name.endswith("/licenses/LICENSE") for name in names)
        assert all(name.startswith("ollama_speedtest/") or ".dist-info/" in name for name in names)
        metadata_name, = (name for name in names if name.endswith("/METADATA"))
        check_metadata(archive.read(metadata_name).decode())
        entry_name, = (name for name in names if name.endswith("/entry_points.txt"))
        entries = configparser.ConfigParser()
        entries.read_string(archive.read(entry_name).decode())
        assert entries["console_scripts"]["ollama-speedtest"] == "ollama_speedtest:main"
        assert entries["console_scripts"]["ollama-speedtest-tui"] == "ollama_speedtest.tui:main"
    with tarfile.open(source) as archive:
        allowed = {"src", "tests", "scripts", "README.md", "LICENSE", "pyproject.toml", "uv.lock", "PKG-INFO", ".gitignore"}
        names = {"/".join(PurePosixPath(member.name).parts[1:]) for member in archive.getmembers() if member.isfile()}
        assert all(PurePosixPath(name).parts[0] in allowed for name in names), names
        assert not any("__pycache__" in name or name.endswith(".pyc") for name in names)
        assert {"README.md", "LICENSE", "pyproject.toml", "src/ollama_speedtest/__init__.py", "src/ollama_speedtest/tui.py"} <= names
        metadata_file = next(member for member in archive.getmembers() if member.name.endswith("/PKG-INFO"))
        with archive.extractfile(metadata_file) as handle:
            check_metadata(handle.read().decode())
    print(f"Validated {wheel.name} and {source.name}")


if __name__ == "__main__":
    main()
