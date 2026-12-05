idf_component_register(
    SRCS "main.cc"
    INCLUDE_DIRS "."
    EMBED_FILES
        "model/mcunet-256kb-1mb_imagenet.tflite"
        "model/dcr2_path0_imagenet.tflite"
    REQUIRES esp_timer esp_psram esp_driver_usb_serial_jtag spi_flash esp32-camera esp-tflite-micro
)
