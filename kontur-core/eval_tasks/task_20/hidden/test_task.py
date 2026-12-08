import unittest
import taskmod

class HiddenTest(unittest.TestCase):
    def test_value(self):
        self.assertEqual(taskmod.value(), 20)
    def test_other(self):
        self.assertEqual(type(taskmod.value()).__name__, "int")

if __name__ == "__main__":
    unittest.main()
