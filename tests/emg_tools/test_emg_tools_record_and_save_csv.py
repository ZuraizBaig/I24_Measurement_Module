import asyncio
import csv
import sys
from pathlib import Path

from science_mode_4 import DeviceI24
from science_mode_4 import SerialPortConnection
from science_mode_4.dyscom.dyscom_types import DyscomPowerModuleType

from i24_emg.acquisition.backend import DyscomBackend
from i24_emg.acquisition.config import I24AcquisitionConfig
from i24_emg.acquisition.i24_acquisition import I24Acquisition
from i24_emg.emg_tools.emg_tools import I24EMGTools


OUTPUT_DIR = Path(
    r"C:\Users\baig\OneDrive - HM Management Services GmbH\Desktop\I24 Programs\I24_EMG_Module\test_output"
)


def validate_csv_file(filename, expected_channels):
    print(f"\nChecking CSV file: {filename.name}")

    if not filename.exists():
        raise AssertionError(f"CSV file does not exist: {filename}")

    if not filename.is_file():
        raise AssertionError(f"CSV path is not a file: {filename}")

    with filename.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        if reader.fieldnames is None:
            raise AssertionError("CSV has no header.")

        print(f"    Columns: {reader.fieldnames}")

        required_columns = ["time_seconds"]

        if "EMG1" in expected_channels:
            required_columns.append("EMG_1")

        if "EMG2" in expected_channels:
            required_columns.append("EMG_2")

        for column in required_columns:
            if column not in reader.fieldnames:
                raise AssertionError(
                    f"Required column '{column}' is missing."
                )

        rows = list(reader)

    if not rows:
        raise AssertionError("CSV contains no data rows.")

    print(f"    Data rows: {len(rows)}")

    for row_number, row in enumerate(rows, start=2):
        try:
            float(row["time_seconds"])

            if "EMG1" in expected_channels:
                float(row["EMG_1"])

            if "EMG2" in expected_channels:
                float(row["EMG_2"])

        except (ValueError, TypeError) as exc:
            raise AssertionError(
                f"Invalid numeric value in CSV row {row_number}."
            ) from exc

    print("    CSV structure ✓")
    print("    Numeric data ✓")

    return len(rows)


async def main():
    if len(sys.argv) < 2:
        print("Usage:")
        print("    python tests\\test_emg_tools_record_and_save_csv.py COM5")
        return

    com_port = sys.argv[1]

    print("=" * 70)
    print("I24 EMG TOOLS - RECORD_AND_SAVE_CSV TEST")
    print("=" * 70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    connection = None
    backend = None
    acquisition = None

    try:
        # ------------------------------------------------------------
        # 1. Open COM port
        # ------------------------------------------------------------
        print(f"\n[1] Opening {com_port}...")
        connection = SerialPortConnection(com_port)
        connection.open()
        print("    OK")

        # ------------------------------------------------------------
        # 2. Create DeviceI24
        # ------------------------------------------------------------
        print("\n[2] Creating DeviceI24...")
        device = DeviceI24(connection)
        await device.initialize()
        print("    Device initialized.")

        # ------------------------------------------------------------
        # 3. Get Dyscom layer
        # ------------------------------------------------------------
        print("\n[3] Getting Dyscom layer...")
        dyscom = device.get_layer_dyscom()
        print("    OK")

        # ------------------------------------------------------------
        # 4. Create backend
        # ------------------------------------------------------------
        print("\n[4] Creating DyscomBackend...")
        backend = DyscomBackend(dyscom)
        print("    OK")

        # ------------------------------------------------------------
        # 5. Power measurement module
        # ------------------------------------------------------------
        print("\n[5] Powering measurement module ON...")
        await backend.power_on(
            DyscomPowerModuleType.MEASUREMENT
        )
        print("    OK")

        # ------------------------------------------------------------
        # 6. Configure I24
        # ------------------------------------------------------------
        print("\n[6] Configuring I24...")

        config = I24AcquisitionConfig(
            buffer_size=10_000,
        )

        print("    Configured signals:")
        for signal_type in config.configured_signal_types:
            print(f"        {signal_type}")

        print("\n    Enabled application channels:")
        for channel in config.enabled_channels:
            print(f"        {channel}")

        print("    OK")

        # ------------------------------------------------------------
        # 7. Create acquisition
        # ------------------------------------------------------------
        print("\n[7] Creating I24Acquisition...")

        acquisition = I24Acquisition(
            backend=backend,
            config=config,
        )

        await acquisition.initialize()

        print(
            f"    Sampling rate: "
            f"{acquisition.sampling_info.sampling_rate_hz} Hz"
        )

        # ------------------------------------------------------------
        # 8. Start acquisition
        # ------------------------------------------------------------
        print("\n[8] Starting acquisition...")
        await acquisition.start()
        print("    OK")

        # ------------------------------------------------------------
        # 9. Create tools
        # ------------------------------------------------------------
        print("\n[9] Creating I24EMGTools...")
        tools = I24EMGTools(acquisition)
        print("    OK")

        # ============================================================
        # TEST 1 - EMG1
        # ============================================================
        emg1_file = OUTPUT_DIR / "record_and_save_emg1.csv"

        print("\n" + "=" * 70)
        print("TEST 1: record_and_save_csv(channel='EMG1')")
        print("=" * 70)

        data = await tools.record_and_save_csv(
            filename=str(emg1_file),
            duration=1.0,
            channel="EMG1",
        )

        print("\nRecord result:")
        print(f"    Time samples: {len(data['time'])}")
        print(f"    EMG1 samples: {len(data['EMG1'])}")

        if "EMG2" in data:
            raise AssertionError(
                "EMG2 should not be returned for channel='EMG1'."
            )

        if len(data["time"]) != 4000:
            raise AssertionError(
                f"Expected 4000 time samples, got {len(data['time'])}."
            )

        if len(data["EMG1"]) != 4000:
            raise AssertionError(
                f"Expected 4000 EMG1 samples, got {len(data['EMG1'])}."
            )

        validate_csv_file(
            emg1_file,
            expected_channels=("EMG1",),
        )

        print("    EMG1 record ✓")
        print("    EMG1 CSV save ✓")

        # ============================================================
        # TEST 2 - EMG2
        # ============================================================
        emg2_file = OUTPUT_DIR / "record_and_save_emg2.csv"

        print("\n" + "=" * 70)
        print("TEST 2: record_and_save_csv(channel='EMG2')")
        print("=" * 70)

        data = await tools.record_and_save_csv(
            filename=str(emg2_file),
            duration=1.0,
            channel="EMG2",
        )

        print("\nRecord result:")
        print(f"    Time samples: {len(data['time'])}")
        print(f"    EMG2 samples: {len(data['EMG2'])}")

        if "EMG1" in data:
            raise AssertionError(
                "EMG1 should not be returned for channel='EMG2'."
            )

        if len(data["time"]) != 4000:
            raise AssertionError(
                f"Expected 4000 time samples, got {len(data['time'])}."
            )

        if len(data["EMG2"]) != 4000:
            raise AssertionError(
                f"Expected 4000 EMG2 samples, got {len(data['EMG2'])}."
            )

        validate_csv_file(
            emg2_file,
            expected_channels=("EMG2",),
        )

        print("    EMG2 record ✓")
        print("    EMG2 CSV save ✓")

        # ============================================================
        # TEST 3 - BOTH
        # ============================================================
        both_file = OUTPUT_DIR / "record_and_save_both.csv"

        print("\n" + "=" * 70)
        print("TEST 3: record_and_save_csv(channel='both')")
        print("=" * 70)

        data = await tools.record_and_save_csv(
            filename=str(both_file),
            duration=1.0,
            channel="both",
        )

        print("\nRecord result:")
        print(f"    Time samples: {len(data['time'])}")
        print(f"    EMG1 samples: {len(data['EMG1'])}")
        print(f"    EMG2 samples: {len(data['EMG2'])}")

        if len(data["time"]) != 4000:
            raise AssertionError(
                f"Expected 4000 time samples, got {len(data['time'])}."
            )

        if len(data["EMG1"]) != 4000:
            raise AssertionError(
                f"Expected 4000 EMG1 samples, got {len(data['EMG1'])}."
            )

        if len(data["EMG2"]) != 4000:
            raise AssertionError(
                f"Expected 4000 EMG2 samples, got {len(data['EMG2'])}."
            )

        validate_csv_file(
            both_file,
            expected_channels=("EMG1", "EMG2"),
        )

        print("    Both-channel record ✓")
        print("    Both-channel CSV save ✓")

        # ============================================================
        # FINAL
        # ============================================================
        print("\n" + "=" * 70)
        print("RECORD_AND_SAVE_CSV() TESTS PASSED")
        print("=" * 70)

        print("\nVerified:")
        print("    record_and_save_csv('EMG1') → PASS")
        print("        4000 time + 4000 EMG1 samples")
        print("        CSV created and validated")

        print("\n    record_and_save_csv('EMG2') → PASS")
        print("        4000 time + 4000 EMG2 samples")
        print("        CSV created and validated")

        print("\n    record_and_save_csv('both') → PASS")
        print("        4000 time + 4000 EMG1 + 4000 EMG2 samples")
        print("        CSV created and validated")

        print(f"\nOutput directory:")
        print(f"    {OUTPUT_DIR}")

    except Exception as exc:
        print("\n" + "=" * 70)
        print("TEST FAILED")
        print("=" * 70)
        print(f"\nError: {exc}")
        raise

    finally:
        # ------------------------------------------------------------
        # Cleanup
        # ------------------------------------------------------------
        if acquisition is not None:
            try:
                await acquisition.stop()
            except Exception:
                pass

        if backend is not None:
            try:
                await backend.power_off(
                    DyscomPowerModuleType.MEASUREMENT
                )
            except Exception:
                pass

        if connection is not None:
            try:
                connection.close()
            except Exception:
                pass


if __name__ == "__main__":
    asyncio.run(main())