idf_component_register(
    SRCS "main.cc"
    INCLUDE_DIRS "."
    EMBED_FILES
        "model/mcunet-256kb-1mb_imagenet.tflite"
        "model/mcunet-vww1.tflite"
    REQUIRES esp_timer esp_psram esp_driver_uart spi_flash esp32-camera esp-tflite-micro
)
