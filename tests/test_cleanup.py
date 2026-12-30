import unittest
from lite.cleanup import refine
from lite.ambient import _recurring_badges


def rows(*items):
    out = []
    start = 0
    for seconds, text in items:
        out.append(dict(start=start, end=start+seconds, text=text))
        start += seconds
    return out


class CleanupTests(unittest.TestCase):
    def test_acknowledgements(self):
        data = rows((2,"你准备好了吗"),(.125,"嗯"),(.25,"好"),(.125,"1234567"),(2,"准备出发"))
        self.assertEqual(refine(data,"zh-Hans"),data)

    def test_numeric_change(self):
        data = rows((1,"我们在第17站下车"),(.125,"我们在第18站下车"),(2,"我们在第17站下车"))
        self.assertEqual(refine(data,"zh-Hans"),data)

    def test_repeated_dialogue(self):
        data = rows((1.5,"请明天再来一次"),(.125,"请明天再来一次"),(2,"请明天再来一次"))
        self.assertEqual(refine(data,"zh-Hans"),data)

    def test_new_second_line(self):
        data = rows((1,"早上好\n今天几点开门"),(.2,"早上好\n明天几点开门"),(1,"早上好\n今天几点开门"))
        self.assertEqual(refine(data,"zh-Hans"),data)

    def test_mixed_words(self):
        data = rows((1,"我们今天来看"),(.65,"ABS（防抱死制动系统）"),(2,"实测结果"))
        self.assertEqual(refine(data,"zh-Hans"),data)

    def test_bridge_and_text(self):
        base = "Look at the sky!"
        data = rows((1,base),(.125,"Look at the skv!"),(1,base))
        self.assertEqual(refine(data,"en"),rows((2.125,base)))
        self.assertEqual(data[1]["text"],"Look at the skv!")

    def test_refrain(self):
        data=rows(*[(4,"唱起那首歌吧" if i%2 else "我们出发"+str(i)) for i in range(62)])
        self.assertFalse(_recurring_badges(data,[r["text"] for r in data]))

    def test_no_empty_output(self):
        data=rows((.125,"这一句很短但很重要"))
        self.assertEqual(refine(data,"zh-Hans"),data)
        self.assertEqual(refine([],"en"),[])
