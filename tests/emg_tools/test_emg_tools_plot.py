import asyncio
import sys

from science_mode_4 import SerialPortConnection
from science_mode_4 import DeviceI24
from science_mode_4.dyscom import DyscomPowerModuleType

from i24_emg.acquisition.backend import DyscomBackend
from i24_emg.acquisition.config import I24AcquisitionConfig
from i24_emg.acquisition.i24_acquisition import I24Acquisition
from i24_emg.emg_tools.emg_tools import I24EMGTools

from science_mode_4.dyscom.dyscom_types  import DyscomInitParams, DyscomSignalType

from science_mode_4.dyscom.ads129x.ads129x_config_register_1 import (
    Ads129xOutputDataRate,
    Ads129xPowerMode,
)

# irgendwie funktioniert Both plotting nicht wegen eines Timout Fehler. 
# nicht zu wichtig weil die funktion von both plotting ist durch isolierten test,
#  nämlich test_emg_tools_both_plots.py, bestätigt.

async def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python tests\\test_emg_tools_plot.py COM5")
        return

    com_port = sys.argv[1]

    print("=" * 70)
    print("I24 EMG TOOLS - PLOT TEST")
    print("=" * 70)

    connection = SerialPortConnection(com_port)

    try:
        # ------------------------------------------------------------
        # 1. Open COM port
        # ------------------------------------------------------------
        print(f"\n[1] Opening {com_port}...")
        connection.open()
        print("    OK")

        # ------------------------------------------------------------
        # 2. Create and initialize DeviceI24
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
        # 5. Power measurement module ON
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
        print("        BI")
        print("        EMG_1")
        print("        EMG_2")
        print("        BREATHING")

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
        # 9. Create EMG tools
        # ------------------------------------------------------------
        print("\n[9] Creating I24EMGTools...")
        tools = I24EMGTools(acquisition)
        print("    OK")

        # ------------------------------------------------------------
        # 10. Test plot - EMG1
        # ------------------------------------------------------------
        print("\n" + "=" * 70)
        print("TEST 1: plot(channel='EMG1')")
        print("=" * 70)

        print("\nA matplotlib window should now appear.")
        print("Close the plot window to continue.")

        data = await tools.plot(
            duration=1.0,
            channel="EMG1",
        )

        print("\nEMG1 plot completed.")
        print(f"    Time samples: {len(data['time'])}")
        print(f"    EMG1 samples: {len(data['EMG1'])}")

        assert len(data["time"]) == 4000
        assert len(data["EMG1"]) == 4000

        print("    EMG1 plot ✓")

        # ------------------------------------------------------------
        # 11. Test plot - EMG2
        # ------------------------------------------------------------
        print("\n" + "=" * 70)
        print("TEST 2: plot(channel='EMG2')")
        print("=" * 70)

        print("\nA matplotlib window should now appear.")
        print("Close the plot window to continue.")

        data = await tools.plot(
            duration=1.0,
            channel="EMG2",
        )

        print("\nEMG2 plot completed.")
        print(f"    Time samples: {len(data['time'])}")
        print(f"    EMG2 samples: {len(data['EMG2'])}")

        assert len(data["time"]) == 4000
        assert len(data["EMG2"]) == 4000

        print("    EMG2 plot ✓")

        # ------------------------------------------------------------
        # 12. Test plot - both
        # ------------------------------------------------------------
        print("\n" + "=" * 70)
        print("TEST 3: plot(channel='both')")
        print("=" * 70)

        print("\nA matplotlib window should now appear.")
        print("Close the plot window to continue.")

        data = await tools.plot(
            duration=1.0,
            channel="both",
        )

        print("\nBoth-channel plot completed.")
        print(f"    Time samples: {len(data['time'])}")
        print(f"    EMG1 samples: {len(data['EMG1'])}")
        print(f"    EMG2 samples: {len(data['EMG2'])}")

        assert len(data["time"]) == 4000
        assert len(data["EMG1"]) == 4000
        assert len(data["EMG2"]) == 4000

        print("    EMG1 + EMG2 plot ✓")

        print("\n" + "=" * 70)
        print("PLOT() TESTS PASSED")
        print("=" * 70)

        print("\nVerified:")
        print("    plot('EMG1') → PASS")
        print("    plot('EMG2') → PASS")
        print("    plot('both') → PASS")

    finally:
        # ------------------------------------------------------------
        # Cleanup
        # ------------------------------------------------------------
        try:
            await acquisition.stop()
        except Exception:
            pass

        try:
            await backend.power_off(
                DyscomPowerModuleType.MEASUREMENT
            )
        except Exception:
            pass

        connection.close()


if __name__ == "__main__":
    asyncio.run(main())