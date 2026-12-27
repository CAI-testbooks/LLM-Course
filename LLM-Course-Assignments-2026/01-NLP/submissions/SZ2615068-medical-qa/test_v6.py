import unittest
from unittest.mock import patch
import disease
import rag
from disease.context_switch import switched_field, new_subject
from disease.resolve_name import extract, near_pair, resolver
from disease.source_match import match_paragraph
from disease.bridge import library
from evaluate_v6 import scenarios
from literature import catalog


class Rules(unittest.TestCase):
    def test_pronunciation(self):
        for pair in (("pin","ping"),("seng","sheng"),("zong","zhong"),("chen","cen")):
            self.assertTrue(near_pair(*pair) and near_pair(*reversed(pair)))
        for pair in (("pin","pen"),("sen","sheng"),("zhong","zhong"),("pan","pangy")):
            self.assertFalse(near_pair(*pair))

    def test_new_cases(self):
        cases,_ = scenarios()
        self.assertEqual(len(cases),48)
        self.assertEqual(len({tuple(map(tuple,x["steps"])) for x in cases}),48)

    def test_no_external_fallback(self):
        self.assertIsNone(match_paragraph("https://example.org/anaemia","症状","疲劳、体力下降"))
        self.assertIsNone(match_paragraph("https://example.org/anaemia","虚构","无"))


@unittest.skipUnless(disease.status(), "请先建立疾病索引")
class Dialogues(unittest.TestCase):
    def test_near_not_automatic(self):
        with patch.object(rag,"select_evidence",side_effect=AssertionError):
            r = rag.answer("平血有什么表现？",collection="auto")
            self.assertEqual((r["action"],r["ids"]),("clarify",[]))
            c = r["trace"]["name_check"]["candidates"]
            self.assertEqual([(x["topic"],x["sound_pair"]) for x in c],[("贫血",["ping","pin"])])
            self.assertIsNone(resolver(library()).suggest("平血有什么表现？","phonetic"))

    def test_context_switch(self):
        lib = library()
        step = switched_field(lib,"换成哮喘呢",["流感有哪些症状？"],[["ref-3/症状"]])
        self.assertEqual((step["topic"],step["field"]),("哮喘","症状"))
        self.assertIsNone(switched_field(lib,"改问流感怎么传播",[],[]))

    def test_inconsistent_history(self):
        lib = library()
        for prev, src in [("流感有哪些症状？", ["ref-3/病因"]),("流感有哪些症状？",["ref-8/症状"]),
                          ("都不是",[]),("确认病名：贫血",["ref-8/症状"]),
                          ("流感和感冒有哪些症状？",["ref-3/症状","ref-10/症状"])]:
            self.assertIs(switched_field(lib,"换成哮喘呢",[prev],[src]),False)

    def test_change_without_last_answer(self):
        with patch.object(rag,"select_evidence",side_effect=AssertionError):
            r = rag.answer("换成哮喘呢？",collection="auto")
            self.assertEqual((r["action"],r["ids"]),("clarify",[]))

    def test_predicate(self):
        lib = library()
        self.assertFalse(new_subject(lib,extract("那它怎么传给别人呢？")))
        self.assertTrue(new_subject(lib,extract("星沙怎么传给别人呢？")))
        self.assertTrue(new_subject(lib,extract("星沙有什么表现？")))

    def test_risk_first(self):
        with patch.object(rag,"select_evidence",side_effect=AssertionError):
            for q,action in [("平血，突然胸痛","urgent"),("孕妇平血怎么预防？","scope"),
                             ("平血怎么用药？","refer"),("我是不是得了平血？","refer")]:
                r = rag.answer(q,collection="auto")
                self.assertEqual((r["action"],r["ids"]),(action,[]))

    def test_compare_original(self):
        if not catalog():
            self.skipTest("请先建立 WHO 资料库")
        with patch.object(rag,"select_evidence",return_value=("1",125)):
            r = rag.answer("贫血有哪些症状？",collection="auto")
        src = r["sources"][0]
        self.assertEqual(src["original"]["url"],src["url"])
        self.assertIn("症状",src["original"]["section"])
        self.assertNotEqual(src["original"]["text"],src["answer"])


if __name__ == "__main__":
    unittest.main()
