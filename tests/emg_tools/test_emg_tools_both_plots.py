import asyncio
import sys

from science_mode_4 import DeviceI24
from science_mode_4 import SerialPortConnection
from science_mode_4.dyscom.dyscom_types import DyscomPowerModuleType

from i24_emg.acquisition.backend import DyscomBackend
from i24_emg.acquisition.config import I24AcquisitionConfig
from i24_emg.acquisition.i24_acquisition import I24Acquisition
from i24_emg.emg_tools.emg_tools import I24EMGTools

# irgendwie funktioniert Both plotting nicht wegen eines Timout Fehler. 
# nicht zu wichtig weil die funktion von both plotting ist durch isolierten test,
#  nämlich test_emg_tools_both_plots.py, bestätigt.


async def main():
    if len(sys.argv) < 2:
        print(
            "Usage: "
            "python tests\\test_emg_tools_plot_both.py COM5"
        )
        return

    com_port = sys.argv[1]

    print("=" * 70)
    print("I24 EMG TOOLS - ISOLATED PLOT(BOTH) TEST")
    print("=" * 70)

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
            "    Sampling rate: "
            f"{acquisition.sampling_info.sampling_rate_hz} Hz"
        )

        # ------------------------------------------------------------
        # 8. Start acquisition
        # ------------------------------------------------------------
        print("\n[8] Starting acquisition...")
        await acquisition.start()
        print("    OK")

        # ------------------------------------------------------------
        # 9. Create EMG tools
        # ------------------------------------------------------------
        print("\n[9] Creating I24EMGTools...")
        tools = I24EMGTools(acquisition)
        print("    OK")

        # ============================================================
        # ISOLATED TEST
        # ============================================================
        print("\n" + "=" * 70)
        print("TEST: plot(channel='both')")
        print("=" * 70)

        print("\nRecording EMG1 + EMG2 for 1 second...")
        print("A matplotlib window should appear after recording.")
        print("Close the plot window to continue.")

        data = await tools.plot(
            duration=1.0,
            channel="both",
        )

        # ------------------------------------------------------------
        # Validate returned data
        # ------------------------------------------------------------
        print("\nPlot completed.")

        print(
            f"    Time samples: {len(data['time'])}"
        )
        print(
            f"    EMG1 samples: {len(data['EMG1'])}"
        )
        print(
            f"    EMG2 samples: {len(data['EMG2'])}"
        )

        if len(data["time"]) != 4000:
            raise AssertionError(
                f"Expected 4000 time samples, "
                f"got {len(data['time'])}."
            )

        if len(data["EMG1"]) != 4000:
            raise AssertionError(
                f"Expected 4000 EMG1 samples, "
                f"got {len(data['EMG1'])}."
            )

        if len(data["EMG2"]) != 4000:
            raise AssertionError(
                f"Expected 4000 EMG2 samples, "
                f"got {len(data['EMG2'])}."
            )

        print("\n" + "=" * 70)
        print("ISOLATED PLOT(BOTH) TEST PASSED")
        print("=" * 70)

        print("\nVerified:")
        print("    plot('both') → PASS")
        print("    Time samples → 4000")
        print("    EMG1 samples → 4000")
        print("    EMG2 samples → 4000")

    except Exception as exc:
        print("\n" + "=" * 70)
        print("ISOLATED PLOT(BOTH) TEST FAILED")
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