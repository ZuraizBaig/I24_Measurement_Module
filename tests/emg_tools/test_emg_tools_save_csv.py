import asyncio
import csv
import sys
from pathlib import Path

from science_mode_4 import DeviceI24
from science_mode_4 import SerialPortConnection

from science_mode_4.dyscom.ads129x.ads129x_config_register_1 import (
    Ads129xOutputDataRate,
    Ads129xPowerMode,
)

from science_mode_4.dyscom.dyscom_types import (
    DyscomInitParams,
    DyscomPowerModuleType,
    DyscomSignalType,
)

from i24_emg.acquisition.i24_acquisition import I24Acquisition
from i24_emg.acquisition.backend import DyscomBackend
from i24_emg.acquisition.config import I24AcquisitionConfig
from i24_emg.emg_tools.emg_tools import I24EMGTools


async def main():

    if len(sys.argv) < 2:
        print()
        print("Usage:")
        print("    python tests\\test_emg_tools_save_csv.py COM5")
        print()
        return

    com_port = sys.argv[1]

    print("=" * 70)
    print("I24 EMG TOOLS - SAVE CSV TEST")
    print("=" * 70)

    connection = None
    acquisition = None
    backend = None

    try:

        # =========================================================
        # 1. Open connection
        # =========================================================

        print(f"\n[1] Opening {com_port}...")

        connection = SerialPortConnection(com_port)
        connection.open()

        print("    OK")

        # =========================================================
        # 2. Create and initialize I24 device
        # =========================================================

        print("\n[2] Creating DeviceI24...")

        device = DeviceI24(connection)

        await device.initialize()

        print("    Device initialized.")

        # =========================================================
        # 3. Get Dyscom layer
        # =========================================================

        print("\n[3] Getting Dyscom layer...")

        dyscom = device.get_layer_dyscom()

        print("    OK")

        # =========================================================
        # 4. Create backend
        # =========================================================

        print("\n[4] Creating DyscomBackend...")

        backend = DyscomBackend(dyscom)

        print("    OK")

        # =========================================================
        # 5. Power measurement module
        # =========================================================

        print("\n[5] Powering measurement module ON...")

        await backend.power_on(
            DyscomPowerModuleType.MEASUREMENT
        )

        print("    OK")

        # =========================================================
        # 6. Configure I24
        # =========================================================

        print("\n[6] Configuring I24...")

        init_params = DyscomInitParams()

        init_params.register_map_ads129x.config_register_1.output_data_rate = (
            Ads129xOutputDataRate.HR_MODE_4_KSPS__LP_MODE_2_KSPS
        )

        init_params.register_map_ads129x.config_register_1.power_mode = (
            Ads129xPowerMode.HIGH_RESOLUTION
        )

        config = I24AcquisitionConfig(
            buffer_size=10_000
        )

        print("    Configured signals:")

        for signal_type in config.configured_signal_types:
            print(f"        {signal_type}")

        print()
        print("    Enabled application channels:")

        for channel in config.enabled_channels:
            print(f"        {channel}")

        print("    OK")

        # =========================================================
        # 7. Create acquisition
        # =========================================================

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

        # =========================================================
        # 8. Start acquisition
        # =========================================================

        print("\n[8] Starting acquisition...")

        await acquisition.start()

        print("    OK")

        # =========================================================
        # 9. Create EMG tools
        # =========================================================

        print("\n[9] Creating I24EMGTools...")

        tools = I24EMGTools(acquisition)

        print("    OK")

        # =========================================================
        # 10. Prepare output directory
        # =========================================================

        output_directory = Path("test_output")
        output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        print(
            f"\n[10] Output directory: "
            f"{output_directory.resolve()}"
        )

        # =========================================================
        # 11. Test save_csv() - EMG1
        # =========================================================

        print("\n" + "=" * 70)
        print("TEST 1: save_csv(channel='EMG1')")
        print("=" * 70)

        emg1_file = output_directory / "emg1.csv"

        saved_emg1 = await tools.save_csv(
            duration=1.0,
            filename=emg1_file,
            channel="EMG1",
            timeout=2.0,
        )

        print("\nEMG1 CSV saved.")
        print(f"    File: {saved_emg1}")
        print(f"    Exists: {saved_emg1.exists()}")

        if not saved_emg1.exists():
            raise AssertionError(
                "EMG1 CSV file was not created."
            )

        with saved_emg1.open(
            mode="r",
            newline="",
            encoding="utf-8",
        ) as csv_file:

            reader = csv.reader(csv_file)

            rows = list(reader)

        header = rows[0]
        data_rows = rows[1:]

        print(f"    Header: {header}")
        print(f"    Data rows: {len(data_rows)}")

        if header != [
            "time_seconds",
            "EMG_1",
        ]:
            raise AssertionError(
                f"Unexpected EMG1 CSV header: {header}"
            )

        if len(data_rows) != 4000:
            raise AssertionError(
                f"Expected 4000 EMG1 data rows, "
                f"got {len(data_rows)}."
            )

        for row in data_rows:

            if len(row) != 2:
                raise AssertionError(
                    f"Expected 2 columns in EMG1 CSV, "
                    f"got {len(row)}: {row}"
                )

        print("    EMG1 CSV ✓")

        # =========================================================
        # 12. Test save_csv() - EMG2
        # =========================================================

        print("\n" + "=" * 70)
        print("TEST 2: save_csv(channel='EMG2')")
        print("=" * 70)

        emg2_file = output_directory / "emg2.csv"

        saved_emg2 = await tools.save_csv(
            duration=1.0,
            filename=emg2_file,
            channel="EMG2",
            timeout=2.0,
        )

        print("\nEMG2 CSV saved.")
        print(f"    File: {saved_emg2}")
        print(f"    Exists: {saved_emg2.exists()}")

        if not saved_emg2.exists():
            raise AssertionError(
                "EMG2 CSV file was not created."
            )

        with saved_emg2.open(
            mode="r",
            newline="",
            encoding="utf-8",
        ) as csv_file:

            reader = csv.reader(csv_file)

            rows = list(reader)

        header = rows[0]
        data_rows = rows[1:]

        print(f"    Header: {header}")
        print(f"    Data rows: {len(data_rows)}")

        if header != [
            "time_seconds",
            "EMG_2",
        ]:
            raise AssertionError(
                f"Unexpected EMG2 CSV header: {header}"
            )

        if len(data_rows) != 4000:
            raise AssertionError(
                f"Expected 4000 EMG2 data rows, "
                f"got {len(data_rows)}."
            )

        for row in data_rows:

            if len(row) != 2:
                raise AssertionError(
                    f"Expected 2 columns in EMG2 CSV, "
                    f"got {len(row)}: {row}"
                )

        print("    EMG2 CSV ✓")

        # =========================================================
        # 13. Test save_csv() - BOTH
        # =========================================================

        print("\n" + "=" * 70)
        print("TEST 3: save_csv(channel='both')")
        print("=" * 70)

        both_file = output_directory / "emg_both.csv"

        saved_both = await tools.save_csv(
            duration=1.0,
            filename=both_file,
            channel="both",
            timeout=2.0,
        )

        print("\nBoth-channel CSV saved.")
        print(f"    File: {saved_both}")
        print(f"    Exists: {saved_both.exists()}")

        if not saved_both.exists():
            raise AssertionError(
                "Both-channel CSV file was not created."
            )

        with saved_both.open(
            mode="r",
            newline="",
            encoding="utf-8",
        ) as csv_file:

            reader = csv.reader(csv_file)

            rows = list(reader)

        header = rows[0]
        data_rows = rows[1:]

        print(f"    Header: {header}")
        print(f"    Data rows: {len(data_rows)}")

        if header != [
            "time_seconds",
            "EMG_1",
            "EMG_2",
        ]:
            raise AssertionError(
                f"Unexpected BOTH CSV header: {header}"
            )

        if len(data_rows) != 4000:
            raise AssertionError(
                f"Expected 4000 BOTH data rows, "
                f"got {len(data_rows)}."
            )

        for row in data_rows:

            if len(row) != 3:
                raise AssertionError(
                    f"Expected 3 columns in BOTH CSV, "
                    f"got {len(row)}: {row}"
                )

        print("    EMG1 + EMG2 CSV ✓")

        # =========================================================
        # 14. Final verification
        # =========================================================

        print("\n" + "=" * 70)
        print("SAVE_CSV() TESTS PASSED")
        print("=" * 70)

        print()
        print("Verified:")

        print(
            "    save_csv('EMG1') "
            "→ time_seconds + EMG_1"
        )

        print(
            "    save_csv('EMG2') "
            "→ time_seconds + EMG_2"
        )

        print(
            "    save_csv('both') "
            "→ time_seconds + EMG_1 + EMG_2"
        )

        print()
        print("Output files:")

        print(
            f"    {emg1_file.resolve()}"
        )

        print(
            f"    {emg2_file.resolve()}"
        )

        print(
            f"    {both_file.resolve()}"
        )

        print()

    except Exception as exc:

        print("\n" + "=" * 70)
        print("SAVE_CSV() TEST FAILED")
        print("=" * 70)

        print(
            f"{type(exc).__name__}: {exc}"
        )

        raise

    finally:

        # =========================================================
        # Safety stop
        # =========================================================

        if acquisition is not None:

            if acquisition.is_running:

                try:
                    await acquisition.stop()
                except Exception:
                    pass

        # =========================================================
        # Power measurement module OFF
        # =========================================================

        if connection is not None and backend is not None:

            try:
                await backend.power_off(
                    DyscomPowerModuleType.MEASUREMENT
                )
            except Exception:
                pass

            # =====================================================
            # Close connection
            # =====================================================

            try:
                connection.close()
            except Exception:
                pass


if __name__ == "__main__":
    asyncio.run(main())