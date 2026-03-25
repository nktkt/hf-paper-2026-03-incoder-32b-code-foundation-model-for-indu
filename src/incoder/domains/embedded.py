"""Embedded systems (C for ARM) utilities.

Covers EmbedCGen benchmark targeting STM32F407 ARM Cortex-M4.
"""

from __future__ import annotations

import re

PERIPHERAL_REGISTERS: dict[str, str] = {
    "GPIOA": "GPIO Port A registers",
    "GPIOB": "GPIO Port B registers",
    "USART1": "USART1 serial communication",
    "SPI1": "SPI1 interface",
    "I2C1": "I2C1 interface",
    "TIM2": "Timer 2",
    "ADC1": "ADC channel 1",
    "DMA1": "DMA controller 1",
    "RCC": "Reset and Clock Control",
    "NVIC": "Nested Vectored Interrupt Controller",
}


def validate_embedded_c(code: str) -> list[str]:
    """Basic validation for embedded C code."""
    issues: list[str] = []

    if "main" not in code and "void" not in code:
        issues.append("No main function or handler found")

    # Check for common embedded patterns
    if "volatile" not in code and any(p in code for p in PERIPHERAL_REGISTERS):
        issues.append("Hardware register access without volatile qualifier")

    braces_open = code.count("{")
    braces_close = code.count("}")
    if braces_open != braces_close:
        issues.append(f"Unbalanced braces: {braces_open} open, {braces_close} close")

    return issues


def extract_includes(code: str) -> list[str]:
    """Extract #include directives."""
    return re.findall(r'#include\s*[<"]([^>"]+)[>"]', code)


def identify_peripherals_used(code: str) -> list[str]:
    """Identify which STM32 peripherals are referenced in the code."""
    used = []
    for peripheral in PERIPHERAL_REGISTERS:
        if peripheral in code:
            used.append(peripheral)
    return used
