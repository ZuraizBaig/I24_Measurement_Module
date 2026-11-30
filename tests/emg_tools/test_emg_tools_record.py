import asyncio
import sys

from science_mode_4 import DeviceI24
from science_mode_4 import SerialPortConnection

from science_mode_4.dyscom.ads129x.ads129x_config_register_1 import (
    Ads129xOutputDataRate,
    Ads129xPowerMode,
)

from science_mode_4.dyscom.dyscom_types import (
    DyscomInitParams,
    DyscomPowerModulePowerType,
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
        print("    python tests\\test_emg_tools.py COM5")
        print()
        return

    com_port = sys.argv[1]

    print("=" * 70)
    print("I24 EMG TOOLS - RECORD TEST")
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
        # 2. Create I24 device
        # =========================================================

        print("\n[2] Creating DeviceI24...")

        device = DeviceI24(connection)

        await device.initialize()

        print("    Device initialized.")

        # =========================================================
        # 3. Get Dyscom
        # =========================================================

        print("\n[3] Getting Dyscom layer...")

        dyscom = device.get_layer_dyscom()

        print("    OK")

        # =========================================================
        # 4. Create backend
        # =========================================================

        backend = DyscomBackend(dyscom)

        print("\n[4] DyscomBackend created.")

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

        init_params.signal_type = [
            DyscomSignalType.BI,
            DyscomSignalType.EMG_1,
            DyscomSignalType.EMG_2,
            DyscomSignalType.BREATHING,
        ]

        init_params.register_map_ads129x.config_register_1.output_data_rate = (
            Ads129xOutputDataRate.HR_MODE_4_KSPS__LP_MODE_2_KSPS
        )

        init_params.register_map_ads129x.config_register_1.power_mode = (
            Ads129xPowerMode.HIGH_RESOLUTION
        )
        '''
        config = I24AcquisitionConfig(
            init_params=init_params,
            buffer_size=10_000,
        )
        '''
        config = I24AcquisitionConfig(
            buffer_size=10_000,
        )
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
        # 10. Test EMG1
        # =========================================================

        print("\n" + "=" * 70)
        print("TEST 1: record(channel='EMG1')")
        print("=" * 70)

        data_emg1 = await tools.record(
            duration=1.0,
            channel="EMG1",
            timeout=2.0,
        )

        print("\nEMG1 recording completed.")

        print(
            f"    Number of time samples: "
            f"{len(data_emg1['time'])}"
        )

        print(
            f"    Number of EMG1 samples: "
            f"{len(data_emg1['EMG1'])}"
        )

        print(
            f"    First 5 EMG1 values: "
            f"{data_emg1['EMG1'][:5]}"
        )

        if "EMG2" in data_emg1:
            raise AssertionError(
                "EMG2 should not be present when "
                "channel='EMG1'."
            )

        print("    EMG1 only ✓")

        # =========================================================
        # 11. Test EMG2
        # =========================================================

        print("\n" + "=" * 70)
        print("TEST 2: record(channel='EMG2')")
        print("=" * 70)

        data_emg2 = await tools.record(
            duration=1.0,
            channel="EMG2",
            timeout=2.0,
        )

        print("\nEMG2 recording completed.")

        print(
            f"    Number of time samples: "
            f"{len(data_emg2['time'])}"
        )

        print(
            f"    Number of EMG2 samples: "
            f"{len(data_emg2['EMG2'])}"
        )

        print(
            f"    First 5 EMG2 values: "
            f"{data_emg2['EMG2'][:5]}"
        )

        if "EMG1" in data_emg2:
            raise AssertionError(
                "EMG1 should not be present when "
                "channel='EMG2'."
            )

        print("    EMG2 only ✓")

        # =========================================================
        # 12. Test BOTH
        # =========================================================

        print("\n" + "=" * 70)
        print("TEST 3: record(channel='both')")
        print("=" * 70)

        data_both = await tools.record(
            duration=1.0,
            channel="both",
            timeout=2.0,
        )

        print("\nBoth-channel recording completed.")

        print(
            f"    Number of time samples: "
            f"{len(data_both['time'])}"
        )

        print(
            f"    Number of EMG1 samples: "
            f"{len(data_both['EMG1'])}"
        )

        print(
            f"    Number of EMG2 samples: "
            f"{len(data_both['EMG2'])}"
        )

        print(
            f"    First 5 EMG1 values: "
            f"{data_both['EMG1'][:5]}"
        )

        print(
            f"    First 5 EMG2 values: "
            f"{data_both['EMG2'][:5]}"
        )

        if "EMG1" not in data_both:
            raise AssertionError(
                "EMG1 is missing from both-channel recording."
            )

        if "EMG2" not in data_both:
            raise AssertionError(
                "EMG2 is missing from both-channel recording."
            )

        print("    EMG1 + EMG2 ✓")

        # =========================================================
        # 13. Final verification
        # =========================================================

        print("\n" + "=" * 70)
        print("RECORD() TESTS PASSED")
        print("=" * 70)

        print()
        print("Verified:")
        print("    record('EMG1')  → EMG1 only")
        print("    record('EMG2')  → EMG2 only")
        print("    record('both')  → EMG1 + EMG2")
        print()

    except Exception as exc:

        print("\n" + "=" * 70)
        print("RECORD() TEST FAILED")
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