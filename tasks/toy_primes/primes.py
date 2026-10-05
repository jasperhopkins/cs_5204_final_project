"""Prime utilities."""


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    i = 2
    while i * i < n:
        if n % i == 0:
            return False
        i += 1
    return True


def count_primes(limit: int) -> int:
    """Number of primes p with p <= limit."""
    return sum(1 for k in range(limit) if is_prime(k))
