"""Temporary world ownership, including failures outside the bake call."""
import importlib
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import Mock, patch

package = types.ModuleType("vibrt_world_tests")
package.__path__ = [str(Path(__file__).resolve().parent)]
sys.modules[package.__name__] = package
with patch.dict(sys.modules, {"bpy": types.ModuleType("bpy")}):
    world_export = importlib.import_module(f"{package.__name__}.world_export")


class TemporaryWorldTests(unittest.TestCase):
    def test_new_and_copied_worlds_are_removed_even_on_error(self):
        for copied in (False, True):
            for fails in (False, True):
                with self.subTest(copied=copied, fails=fails):
                    temporary = types.SimpleNamespace(name="old")
                    worlds = Mock()
                    worlds.new.return_value = temporary
                    source = Mock() if copied else None
                    if source is not None:
                        source.copy.return_value = temporary
                    with patch.object(world_export.bpy, "data", types.SimpleNamespace(worlds=worlds), create=True):
                        try:
                            with world_export._temporary_world("temporary", source=source) as actual:
                                self.assertIs(actual, temporary)
                                self.assertEqual(actual.name, "temporary")
                                if fails:
                                    raise RuntimeError("node construction failed")
                        except RuntimeError as error:
                            self.assertEqual(str(error), "node construction failed")
                    worlds.remove.assert_called_once_with(temporary, do_unlink=True)
                    if copied:
                        source.copy.assert_called_once_with()
                        worlds.new.assert_not_called()
                    else:
                        worlds.new.assert_called_once_with("temporary")

    def test_branch_bake_cleanup_and_cache_on_all_exit_paths(self):
        for outcome in ("missing_output", "bake_error", "no_pixels", "postprocess_error", "success"):
            with self.subTest(outcome=outcome):
                surface = types.SimpleNamespace(links=[])
                output = types.SimpleNamespace(inputs={"Surface": surface})
                branch = types.SimpleNamespace(name="branch", bl_idname="ShaderNodeBackground",
                                               outputs={"Background": object()})
                nodes = {} if outcome == "missing_output" else {"World Output": output, "branch": branch}
                temporary = types.SimpleNamespace(name="copy", node_tree=types.SimpleNamespace(nodes=nodes, links=Mock()))
                source = Mock(name="world")
                source.copy.return_value = temporary
                worlds = Mock()
                context = world_export.ExportContext()
                pixels = object()
                result = None if outcome == "no_pixels" else (pixels, 8, 4)
                error = RuntimeError("bake failed") if outcome == "bake_error" else None
                with patch.object(world_export.bpy, "data", types.SimpleNamespace(worlds=worlds), create=True), \
                     patch.object(world_export, "_bake_sky_world_to_pixels", return_value=result, side_effect=error), \
                     patch.object(world_export, "_emit", side_effect=RuntimeError("log failed") if outcome == "postprocess_error" else None):
                    if outcome == "postprocess_error":
                        with self.assertRaisesRegex(RuntimeError, "log failed"):
                            world_export._prebake_world_branch_alone(source, branch, w=8, h=4,
                                cache_key="key", role="lighting", context=context)
                    else:
                        world_export._prebake_world_branch_alone(source, branch, w=8, h=4,
                            cache_key="key", role="lighting", context=context)
                worlds.remove.assert_called_once_with(temporary, do_unlink=True)
                if outcome in ("success", "postprocess_error"):
                    self.assertEqual(context.sky_maps["key"], (pixels, 8, 4, None))
                else:
                    self.assertFalse(context.sky_maps)


if __name__ == "__main__":
    unittest.main()
