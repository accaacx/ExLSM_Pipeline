"""
script_config.py
================
Settings for each script are read from a JSON file with the same name, in the
same folder as the script:  train_soma_rf.py  ->  train_soma_rf.json

  * If the JSON file does not exist, it is created with the default settings
    and the script stops, so you can edit it first.
  * A different settings file can be given on the command line:
        python train_soma_rf.py other_settings.json
  * In JSON, write Windows paths with forward slashes:  "F:/Data/Soma"
    (or double backslashes "F:\\\\Data\\\\Soma"); null means "not set".

The JSON files are listed in .gitignore, so changing a folder or a value never
shows up as a change to the scripts in Git.
"""
import json
import re
import sys
from pathlib import Path


def to_json(settings):
    """Pretty JSON with short number lists kept on one line: [0.229, 0.229, 1.0]."""
    text = json.dumps(settings, indent=4, ensure_ascii=False)
    return re.sub(r"\[\s*([-0-9.eE]+(?:,\s*[-0-9.eE]+)*)\s*\]",
                  lambda m: "[" + ", ".join(x.strip() for x in m.group(1).split(",")) + "]", text)


def load_config(script_file, defaults):
    script = Path(script_file).resolve()
    arg = next((a for a in sys.argv[1:] if a.lower().endswith(".json")), None)
    path = Path(arg) if arg else script.with_suffix(".json")

    if not path.exists():
        path.write_text(to_json(defaults), encoding="utf-8")
        print(f"Created settings file:\n    {path}\n"
              f"Edit the folders and values in it, then run {script.name} again.")
        sys.exit(0)

    try:
        with open(path, encoding="utf-8") as f:
            cfg = json.load(f)
    except json.JSONDecodeError as e:
        sys.exit(f"Could not read {path.name}: {e}\n"
                 'Tip: in JSON, Windows paths need forward slashes ("F:/Data") '
                 'or double backslashes ("F:\\\\Data").')

    unknown = [k for k in cfg if k not in defaults]
    missing = [k for k in defaults if k not in cfg]
    if unknown:
        print(f"  NOTE: {path.name} has setting(s) this script does not use: {', '.join(unknown)}")
    if missing:
        print(f"  NOTE: {path.name} has no value for {', '.join(missing)} - using the default")
    print(f"Settings: {path}")
    return {**defaults, **{k: v for k, v in cfg.items() if k in defaults}}
