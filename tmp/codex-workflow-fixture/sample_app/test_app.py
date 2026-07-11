import unittest

from app import greet


class GreetingTest(unittest.TestCase):
    def test_trims_outer_spaces(self):
        self.assertEqual(greet("  ada lovelace  "), "Hello, Ada Lovelace!")

    def test_collapses_inner_spaces(self):
        self.assertEqual(greet("grace   hopper"), "Hello, Grace Hopper!")


if __name__ == "__main__":
    unittest.main()
