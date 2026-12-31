"""The tests build their own small graph from made-up requirements in a temporary folder.
They never read or change your data/ folder, so they give the same result whatever spec you loaded."""
import csv
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# Made up for the tests, worded so that the extraction rules can read them. IDs: SWS_DEMO_00001 to SWS_DEMO_00012.
REQUIREMENTS = [
    "If CanIf_SetControllerMode(ControllerId, CAN_CS_STOPPED) or CanIf_ControllerBusOff(ControllerId) is called, the demo module shall set the PDU channel mode of that channel to CANIF_TX_OFFLINE.",
    "Demo mode list: CANIF_OFFLINE 0x00 Transmit and receive path of the corresponding channel are disabled, CANIF_TX_OFFLINE 0x01 Transmit path of the corresponding channel is disabled.",
    "CanIf_Transmit() shall not accept a request, if the controller mode is different to CAN_CS_STARTED and the channel mode offers no online transmit path.",
    "As a first step, during initialization CanIf shall switch every channel to CANIF_OFFLINE.",
    "For a channel switching to CANIF_OFFLINE mode CanIf shall: prevent forwarding of transmit requests CanIf_Transmit() to the driver and clear the corresponding CanIf transmit buffers.",
    "If CanIf_SetPduMode(ControllerId, CANIF_TX_OFFLINE) is called, the PnTxFilter of the demo controller shall be enabled.",
    "If the PnTxFilter of a controller is enabled, CanIf shall block all Tx requests made with CanIf_Transmit().",
    "CanIf_SetBaudrate() shall call Can_SetBaudrate() with the new bit rate.",
    "The header file DemoMirror.h shall be included if bus mirroring is switched on.",
    "When callback CanIf_ControllerBusOff() is called, CanIf shall call CanSM_ControllerBusOff() so that recovery can start.",
    "A demo counter shall count every received frame.",
    "The demo module shall keep its version number in a constant.",
]


@pytest.fixture(scope="session")
def demo_kg(tmp_path_factory):
    from graph import KG
    folder = tmp_path_factory.mktemp("demo")
    (folder / "data").mkdir()
    source = folder / "demo.csv"
    with open(source, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "page", "text"])
        writer.writerows([f"SWS_DEMO_{i:05}", 1, f"⌈{text}⌋"] for i, text in enumerate(REQUIREMENTS, 1))
    env = {**os.environ, "PYTHONUTF8": "1"}
    for command in (["build_chunks.py", "--csv", str(source)], ["extract.py"]):
        subprocess.run([sys.executable, os.path.join(ROOT, command[0]), *command[1:]], cwd=folder, env=env, check=True)
    return KG(folder / "data" / "chunks.jsonl", folder / "data" / "triples.jsonl", folder / "no_links.csv")


@pytest.fixture(scope="session")
def solver(demo_kg):
    from solve import Solver
    return Solver(demo_kg)
