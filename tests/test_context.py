from lite.context import clean
import unittest


class Context(unittest.TestCase):
    def test_companion(self):
        frames=[(i/8,[("Station name",.97,(2,5,120,30)),("Sentence "+str(i//16),.96,(200,40,500,75))]) for i in range(180)]
        result,n=clean(frames,22.5)
        self.assertEqual(n,1)
        self.assertEqual(result[0][1],"Sentence 0")

    def test_repeated_standalone(self):
        result,n=clean([(i/8,[("Good morning",.92,(5,5,150,28))]) for i in range(200)],25)
        self.assertEqual(n,0)
        self.assertEqual(result[-1][1],"Good morning")
