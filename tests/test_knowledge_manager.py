import json
import tempfile
import unittest
from pathlib import Path

from ai.learning import LearningSystem
from ai.knowledge_manager import KnowledgeManager


class TestKnowledgeManager(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.base_path = Path(self.temp_dir.name)

        learning = LearningSystem(
            file_path=self.base_path / "learned.json"
        )

        self.manager = KnowledgeManager(
            learning=learning,
            file_path=self.base_path / "export.json"
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_update_and_search(self):
        self.manager.update("What is AI?", "Artificial Intelligence")

        self.assertEqual(
            self.manager.search("What is AI?"),
            "Artificial Intelligence"
        )

    def test_gravity_has_a_direct_knowledge_answer(self):
        answer = self.manager.search("What is gravity?")
        self.assertIn("force of attraction", answer)
        self.assertIn("Earth's gravity", answer)

    def test_atom_and_molecule_difference_has_relevant_answer(self):
        answer = self.manager.search(
            "What is the difference between an atom and a molecule?"
        )
        self.assertIn("basic unit of a chemical element", answer)
        self.assertIn("two or more atoms", answer)
        self.assertNotIn("Machine learning", answer)

    def test_dna_question_has_a_direct_knowledge_answer(self):
        answer = self.manager.search("What is DNA and what does it do?")
        self.assertIn("stores genetic instructions", answer)
        self.assertIn("grow, develop and function", answer)

    def test_gravity_accepts_define_and_explain_variants(self):
        for question in ("Define gravity", "Explain gravity"):
            with self.subTest(question=question):
                self.assertIn(
                    "force of attraction",
                    self.manager.search(question)
                )

    def test_zora_identity_and_creator_answers(self):
        self.assertEqual(
            self.manager.search("What is Zora AI?"),
            "Zora AI is an AI project created by Nayan Boro. "
            "It can answer questions, learn new answers from users and "
            "remember them."
        )
        self.assertEqual(
            self.manager.search("Who created Zora AI?"),
            "Zora AI was created by Nayan Boro."
        )

    def test_similar_learned_question_matches(self):
        self.manager.update(
            "What can Zora AI learn from users?",
            "Zora AI can learn new answers from users and remember them."
        )

        self.assertEqual(
            self.manager.search("What can Zora AI learn from people?"),
            "Zora AI can learn new answers from users and remember them."
        )

    def test_zora_learning_question_variants_return_same_answer(self):
        expected = "Zora AI can learn new answers from users and remember them."
        questions = [
            "What can Zora AI learn from people?",
            "What can Zora AI learn?",
            "What is Zora AI able to learn?",
        ]

        for question in questions:
            with self.subTest(question=question):
                self.assertEqual(self.manager.search(question), expected)

    def test_unrelated_question_does_not_match_learned_answer(self):
        self.manager.update(
            "What can Zora AI learn?",
            "Zora AI can learn new answers from users."
        )

        self.assertIsNone(
            self.manager.search("What is the weather like today?")
        )

    def test_ambiguous_similar_questions_are_rejected(self):
        self.manager.update("What does Zora AI learn?", "Answer one.")
        self.manager.update("What can Zora AI learn?", "Answer two.")

        self.assertIsNone(
            self.manager.search("What Zora AI learn?")
        )

    def test_delete(self):
        self.manager.update("Hello", "Hi")

        self.assertTrue(self.manager.delete("Hello"))
        self.assertIsNone(self.manager.search("Hello"))

    def test_get_all(self):
        self.manager.update("Hello", "Hi")

        self.assertEqual(
            self.manager.get_all(),
            {"hello": "Hi"}
        )

    def test_statistics(self):
        self.manager.update("Hello", "Hi")
        self.manager.update("Bye", "Goodbye")

        stats = self.manager.get_statistics()

        self.assertEqual(stats["total_entries"], 2)

    def test_export_data(self):
        self.manager.update("Hello", "Hi")

        export_path = self.base_path / "export.json"

        self.assertTrue(self.manager.export_data(export_path))

        with export_path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        self.assertEqual(data, {"hello": "Hi"})

    def test_import_data(self):
        import_path = self.base_path / "import.json"

        import_path.write_text(
            json.dumps({"hello": "Hi"}),
            encoding="utf-8"
        )

        count = self.manager.import_data(import_path)

        self.assertEqual(count, 1)
        self.assertEqual(self.manager.search("hello"), "Hi")

    def test_import_overwrite(self):
        self.manager.update("Old question", "Old answer")

        import_path = self.base_path / "import.json"
        import_path.write_text(
            json.dumps({"New question": "New answer"}),
            encoding="utf-8"
        )

        self.manager.import_data(import_path, overwrite=True)

        self.assertIsNone(self.manager.search("Old question"))
        self.assertEqual(
            self.manager.search("New question"),
            "New answer"
        )

    def test_invalid_import_data(self):
        import_path = self.base_path / "invalid.json"
        import_path.write_text(
            json.dumps(["invalid"]),
            encoding="utf-8"
        )

        with self.assertRaises(ValueError):
            self.manager.import_data(import_path)

    def test_invalid_overwrite_type(self):
        import_path = self.base_path / "import.json"
        import_path.write_text("{}", encoding="utf-8")

        with self.assertRaises(TypeError):
            self.manager.import_data(import_path, overwrite="yes")


if __name__ == "__main__":
    unittest.main()
