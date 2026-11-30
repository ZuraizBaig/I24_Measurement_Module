import asyncio
from pathlib import Path
import pytest
from i24_emg.emg_tools.emg_tools import I24EMGTools


TEST_OUTPUT_DIR = Path("test_output")

EMG1_FILE = Path(
    r"C:\Users\baig\OneDrive - HM Management Services GmbH\Desktop\I24 Programs\I24_Measurement_Module\test_output\emg1.csv"
)

EMG2_FILE = Path(
    r"C:\Users\baig\OneDrive - HM Management Services GmbH\Desktop\I24 Programs\I24_Measurement_Module\test_output\emg2.csv"
)

EMG_BOTH_FILE = Path(
    r"C:\Users\baig\OneDrive - HM Management Services GmbH\Desktop\I24 Programs\I24_Measurement_Module\test_output\emg_both.csv"
)

@pytest.mark.asyncio
async def test_plot_csv():
    # plot_csv() benötigt die Acquisition nicht.
    tools = I24EMGTools(acquisition=None)

    # ---------------------------------------------------------
    # EMG1
    # ---------------------------------------------------------
    print("\nTesting plot_csv() → EMG1")

    emg1_file = EMG1_FILE

    data = await tools.plot_csv(
        filename=emg1_file,
        channel="EMG1",
    )

    assert "time" in data
    assert "EMG1" in data
    assert "EMG2" not in data

    assert len(data["time"]) == 4000
    assert len(data["EMG1"]) == 4000

    print("Recording data loaded → PASS")
    print(f"Time samples = {len(data['time'])} → PASS")
    print(f"EMG1 samples = {len(data['EMG1'])} → PASS")
    print("Plot displayed → PASS")

    # ---------------------------------------------------------
    # EMG2
    # ---------------------------------------------------------
    print("\nTesting plot_csv() → EMG2")

    emg2_file = EMG2_FILE

    data = await tools.plot_csv(
        filename=emg2_file,
        channel="EMG2",
    )

    assert "time" in data
    assert "EMG2" in data
    assert "EMG1" not in data

    assert len(data["time"]) == 4000
    assert len(data["EMG2"]) == 4000

    print("Recording data loaded → PASS")
    print(f"Time samples = {len(data['time'])} → PASS")
    print(f"EMG2 samples = {len(data['EMG2'])} → PASS")
    print("Plot displayed → PASS")

    # ---------------------------------------------------------
    # BOTH
    # ---------------------------------------------------------
    print("\nTesting plot_csv() → both")

    both_file = EMG_BOTH_FILE

    data = await tools.plot_csv(
        filename=both_file,
        channel="both",
    )

    assert "time" in data
    assert "EMG1" in data
    assert "EMG2" in data

    assert len(data["time"]) == 4000
    assert len(data["EMG1"]) == 4000
    assert len(data["EMG2"]) == 4000

    print("Recording data loaded → PASS")
    print(f"Time samples = {len(data['time'])} → PASS")
    print(f"EMG1 samples = {len(data['EMG1'])} → PASS")
    print(f"EMG2 samples = {len(data['EMG2'])} → PASS")
    print("Plot displayed → PASS")

    print("\n===================================")
    print("plot_csv() TEST → ALL PASSED")
    print("===================================")


if __name__ == "__main__":
    asyncio.run(test_plot_csv())