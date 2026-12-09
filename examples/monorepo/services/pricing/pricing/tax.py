from pricing.core import discount

RATE = 0.2


def with_tax(price: float, percent_off: float = 0) -> float:
    return round(discount(price, percent_off) * (1 + RATE), 2)
