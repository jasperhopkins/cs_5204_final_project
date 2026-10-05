import unittest

from primes import count_primes, is_prime


class TestPrimes(unittest.TestCase):
    def test_small(self):
        self.assertEqual(
            [k for k in range(30) if is_prime(k)], [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
        )

    def test_squares_are_not_prime(self):
        for p in (2, 3, 5, 7, 11, 101):
            self.assertFalse(is_prime(p * p), p * p)

    def test_count_inclusive(self):
        self.assertEqual(count_primes(13), 6)

    def test_count_large(self):
        # Deliberately CPU-heavy, so test runs show up as CPU-bound tool steps.
        self.assertEqual(count_primes(400_000), 33_860)


if __name__ == "__main__":
    unittest.main()
