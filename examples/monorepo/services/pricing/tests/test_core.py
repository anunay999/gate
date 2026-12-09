import unittest

from pricing.core import discount


class CoreTest(unittest.TestCase):
    def test_discount(self):
        self.assertEqual(discount(100, 25), 75)
