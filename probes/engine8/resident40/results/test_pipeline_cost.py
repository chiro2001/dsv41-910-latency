import unittest

from pipeline_cost import engine, repeated, timeline


def task(n):
    return dict(run=str(n), mode="on", build="1", device_task_s=10,
                init_inside_constructor_s=5, llm_constructor_s=7, other_s=3)


def stage(a, b, kind):
    return dict(kind=kind, start_s=a, end_s=b, elapsed_s=b-a,
                stage="device" if kind != "cpu" else "compile")


class TestCosts(unittest.TestCase):
    def test_nested(self):
        rows = [task(1), task(2)]
        self.assertEqual(engine(rows)["constructor_pct"], 70)
        self.assertEqual(engine(rows)["wall_s"], 20)
        with self.assertRaises(ValueError):
            engine([task(1), task(1)])
        for name, value in [("init_inside_constructor_s", 9), ("other_s", 4),
                            ("device_task_s", float("inf"))]:
            with self.assertRaises(ValueError):
                engine([{**task(1), name: value}])

    def test_timeline(self):
        rows = [stage(0, 8, "check"), stage(4, 12, "cpu"), stage(10, 14, "quick")]
        result = timeline(rows)
        self.assertEqual((result["cpu_overlapped_s"], result["between_tasks_s"]), (6, 2))
        with self.assertRaises(ValueError):
            timeline(rows + [stage(7, 9, "on")])

    def test_scope(self):
        warm = dict(launches=1, rounds=2, build="1", loaded_s=7, first_s=2,
                    second_s=2, launch_to_exit_s=12)
        x = repeated([task(9), task(10)], warm)
        self.assertEqual(x["if_only_second_load_removed_s"], 13)
        for k, v in [("build", "2"), ("launches", 2), ("second_s", 5)]:
            with self.assertRaises(ValueError):
                repeated([task(1), task(2)], dict(warm, **{k: v}))
