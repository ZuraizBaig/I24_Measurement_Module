import asyncio
import sys


from science_mode_4 import DeviceI24
from science_mode_4 import SerialPortConnection

from science_mode_4.dyscom.ads129x.ads129x_config_register_1 import (
    Ads129xOutputDataRate,
    Ads129xPowerMode,
)

from science_mode_4.dyscom.dyscom_types import (
    DyscomPowerModuleType,
)

from i24_emg.acquisition.i24_acquisition import (
    I24Acquisition,
)

from i24_emg.acquisition.backend import (
    DyscomBackend,
)

from i24_emg.acquisition.config import (
    I24AcquisitionConfig,
    I24_SIGNAL_TYPES,
)

from i24_emg.acquisition.models import (
    I24Channel,
)


async def main():

    print("=" * 70)
    print("I24 ACQUISITION LIBRARY - HARDWARE TEST")
    print("=" * 70)

    # =========================================================
    # 1. Get COM port
    # =========================================================

    if len(sys.argv) < 2:

        print()
        print("Usage:")
        print(
            "    python tests\\test_i24_acquisition.py COM5"
        )
        print()

        return

    com_port = sys.argv[1]

    print(f"\nCOM port: {com_port}")

    connection = None
    acquisition = None
    backend = None

    try:

        # =====================================================
        # 2. Open serial connection
        # =====================================================

        print("\n[1] Opening serial connection...")

        connection = SerialPortConnection(com_port)

        connection.open()

        print("    OK")

        # =====================================================
        # 3. Create I24 device
        # =====================================================

        print("\n[2] Creating DeviceI24...")

        device = DeviceI24(connection)

        await device.initialize()

        print("    Device initialized.")

        # =====================================================
        # 4. Get Dyscom layer
        # =====================================================

        print("\n[3] Getting Dyscom layer...")

        dyscom = device.get_layer_dyscom()

        print("    OK")

        # =====================================================
        # 5. Create our backend
        # =====================================================

        backend = DyscomBackend(dyscom)

        print("\n    DyscomBackend created.")

        # =====================================================
        # 6. Power measurement module ON
        # =====================================================

        print(
            "\n[4] Powering measurement module ON..."
        )

        await backend.power_on(
            DyscomPowerModuleType.MEASUREMENT
        )

        print("    OK")

        # =====================================================
        # 7. Create fixed I24 acquisition configuration
        # =====================================================

        print(
            "\n[5] Creating fixed I24 acquisition configuration..."
        )

        config = I24AcquisitionConfig(
            buffer_size=10_000,
        )

        print("    Configuration created.")

        # -----------------------------------------------------
        # Verify fixed I24 signal configuration
        # -----------------------------------------------------

        print("\n    Fixed I24 signal configuration:")

        expected_signals = (
            "BI",
            "EMG_1",
            "EMG_2",
            "BREATHING",
        )

        actual_signals = tuple(
            signal.name
            for signal in config.configured_signal_types
        )

        print(
            f"        {actual_signals}"
        )

        if actual_signals != expected_signals:

            raise AssertionError(
                "Fixed I24 signal configuration is incorrect. "
                f"Expected {expected_signals}, "
                f"got {actual_signals}"
            )

        print(
            "        BI -> Channel 1 -> PASS"
        )

        print(
            "        EMG_1 -> Channel 2 -> PASS"
        )

        print(
            "        EMG_2 -> Channel 3 -> PASS"
        )

        print(
            "        BREATHING -> Channel 4 -> PASS"
        )

        # -----------------------------------------------------
        # Verify enabled application channels
        # -----------------------------------------------------

        print(
            "\n    Enabled application channels:"
        )

        for channel in config.enabled_channels:

            print(
                f"        {channel}"
            )

        expected_channels = (
            I24Channel.EMG1,
            I24Channel.EMG2,
        )

        if config.enabled_channels != expected_channels:

            raise AssertionError(
                "Unexpected enabled I24 channels. "
                f"Expected {expected_channels}, "
                f"got {config.enabled_channels}"
            )

        print(
            "\n    Fixed I24 configuration -> PASS"
        )

        # =====================================================
        # 8. Configure ADS129x acquisition settings
        # =====================================================

        print(
            "\n[6] Configuring ADS129x acquisition..."
        )

        init_params = config.init_params

        init_params.register_map_ads129x.config_register_1.output_data_rate = (
            Ads129xOutputDataRate.HR_MODE_4_KSPS__LP_MODE_2_KSPS
        )

        init_params.register_map_ads129x.config_register_1.power_mode = (
            Ads129xPowerMode.HIGH_RESOLUTION
        )

        print(
            "    Output data rate: 4 kSPS"
        )

        print(
            "    Power mode: HIGH_RESOLUTION"
        )

        # =====================================================
        # 9. Create I24Acquisition
        # =====================================================

        print(
            "\n[7] Creating I24Acquisition..."
        )

        acquisition = I24Acquisition(
            backend=backend,
            config=config,
        )

        print(
            "    I24Acquisition created."
        )

        # =====================================================
        # 10. Initialize acquisition
        # =====================================================

        print(
            "\n[8] Initializing I24 acquisition..."
        )

        await acquisition.initialize()

        print("    OK")

        print(
            f"    Sampling rate: "
            f"{acquisition.sampling_info.sampling_rate_hz} Hz"
        )

        print(
            f"    Frequency enum: "
            f"{backend.frequency_out}"
        )

        print(
            f"    Measurement file ID: "
            f"{backend.measurement_file_id}"
        )

        # -----------------------------------------------------
        # Verify sampling rate
        # -----------------------------------------------------

        expected_sampling_rate = 4000

        if (
            acquisition.sampling_info.sampling_rate_hz
            != expected_sampling_rate
        ):

            raise AssertionError(
                "Unexpected sampling rate. "
                f"Expected {expected_sampling_rate} Hz, "
                f"got "
                f"{acquisition.sampling_info.sampling_rate_hz} Hz"
            )

        print(
            "    Sampling rate 4000 Hz -> PASS"
        )

        # =====================================================
        # 11. Start acquisition
        # =====================================================

        print(
            "\n[9] Starting acquisition..."
        )

        await acquisition.start()

        print("    OK")

        print(
            f"    is_running = "
            f"{acquisition.is_running}"
        )

        if not acquisition.is_running:

            raise AssertionError(
                "Acquisition did not enter running state."
            )

        # =====================================================
        # 12. Read live frames
        # =====================================================

        print(
            "\n[10] Reading live EMG frames"
        )

        print("=" * 70)

        number_of_frames = 20

        last_frame = None

        for i in range(number_of_frames):

            frame = await acquisition.read_frame(
                timeout=2.0
            )

            last_frame = frame

            print(
                f"\nFRAME {i + 1}"
            )

            print("-" * 70)

            print(
                f"time_offset = "
                f"{frame.time_offset}"
            )

            print(
                f"number of EMG samples = "
                f"{len(frame.samples)}"
            )

            for sample in frame.samples:

                print(
                    f"packet_index={sample.packet_index} | "
                    f"channel={sample.channel} | "
                    f"signal_type={sample.signal_type} | "
                    f"value={sample.value} | "
                    f"status={sample.status}"
                )

        # =====================================================
        # 13. Verify I24 mapping
        # =====================================================

        print(
            "\n[11] Verifying fixed I24 EMG mapping..."
        )

        if last_frame is None:

            raise AssertionError(
                "No frame was received."
            )

        if len(last_frame.samples) != 2:

            raise AssertionError(
                f"Expected 2 EMG samples, "
                f"got {len(last_frame.samples)}"
            )

        emg1 = last_frame.samples[0]
        emg2 = last_frame.samples[1]

        # -----------------------------------------------------
        # EMG1
        # -----------------------------------------------------

        if emg1.packet_index != 2:

            raise AssertionError(
                "EMG1 packet mapping is incorrect. "
                f"Expected packet index 2, "
                f"got {emg1.packet_index}"
            )

        if emg1.channel != I24Channel.EMG1:

            raise AssertionError(
                "EMG1 channel mapping is incorrect. "
                f"Expected {I24Channel.EMG1}, "
                f"got {emg1.channel}"
            )

        if emg1.signal_type != "EMG_1":

            raise AssertionError(
                "EMG1 signal type is incorrect. "
                f"Expected EMG_1, "
                f"got {emg1.signal_type}"
            )

        # -----------------------------------------------------
        # EMG2
        # -----------------------------------------------------

        if emg2.packet_index != 3:

            raise AssertionError(
                "EMG2 packet mapping is incorrect. "
                f"Expected packet index 3, "
                f"got {emg2.packet_index}"
            )

        if emg2.channel != I24Channel.EMG2:

            raise AssertionError(
                "EMG2 channel mapping is incorrect. "
                f"Expected {I24Channel.EMG2}, "
                f"got {emg2.channel}"
            )

        if emg2.signal_type != "EMG_2":

            raise AssertionError(
                "EMG2 signal type is incorrect. "
                f"Expected EMG_2, "
                f"got {emg2.signal_type}"
            )

        print(
            "    EMG1 -> packet index 2 -> PASS"
        )

        print(
            "    EMG1 -> I24Channel.EMG1 -> PASS"
        )

        print(
            "    EMG1 -> EMG_1 -> PASS"
        )

        print(
            "    EMG2 -> packet index 3 -> PASS"
        )

        print(
            "    EMG2 -> I24Channel.EMG2 -> PASS"
        )

        print(
            "    EMG2 -> EMG_2 -> PASS"
        )

        # =====================================================
        # 14. Check acquisition statistics
        # =====================================================

        print(
            "\n[12] Acquisition statistics"
        )

        print(
            f"    Frames received: "
            f"{acquisition.sampling_info.number_of_samples}"
        )

        print(
            f"    Buffer length: "
            f"{len(acquisition.buffer)}"
        )

        print(
            f"    Sampling rate: "
            f"{acquisition.sampling_info.sampling_rate_hz} Hz"
        )

        if len(acquisition.buffer) != number_of_frames:

            raise AssertionError(
                "Unexpected buffer length. "
                f"Expected {number_of_frames}, "
                f"got {len(acquisition.buffer)}"
            )

        print(
            "    Buffer length -> PASS"
        )

        # =====================================================
        # 15. Stop acquisition
        # =====================================================

        print(
            "\n[13] Stopping acquisition..."
        )

        await acquisition.stop()

        print("    OK")

        print(
            f"    is_running = "
            f"{acquisition.is_running}"
        )

        if acquisition.is_running:

            raise AssertionError(
                "Acquisition is still running."
            )

        # =====================================================
        # Final result
        # =====================================================

        print("\n" + "=" * 70)

        print(
            "I24 ACQUISITION TEST PASSED"
        )

        print("=" * 70)

    except Exception as exc:

        print("\n" + "=" * 70)

        print(
            "I24 ACQUISITION TEST FAILED"
        )

        print("=" * 70)

        print(
            f"{type(exc).__name__}: {exc}"
        )

        raise

    finally:

        # -----------------------------------------------------
        # Safety stop
        # -----------------------------------------------------

        if acquisition is not None:

            if acquisition.is_running:

                try:

                    await acquisition.stop()

                except Exception:

                    pass

        # -----------------------------------------------------
        # Power measurement module OFF
        # -----------------------------------------------------

        if (
            connection is not None
            and backend is not None
        ):

            try:

                await backend.power_off(
                    DyscomPowerModuleType.MEASUREMENT
                )

            except Exception:

                pass

        # -----------------------------------------------------
        # Close serial connection
        # -----------------------------------------------------

        if connection is not None:

            try:

                connection.close()

            except Exception:

                pass


if __name__ == "__main__":

    asyncio.run(main())