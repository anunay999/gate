import unittest

from pricing.tax import with_tax


class TaxTest(unittest.TestCase):
    def test_with_tax(self):
        self.assertEqual(with_tax(100), 120)
