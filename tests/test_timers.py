"""HA service tests. Run with Python 3.14 and homeassistant==2026.12.3."""

import asyncio
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if find_spec("homeassistant") is None:
    raise unittest.SkipTest("Timer tests require Home Assistant")

from homeassistant import loader
from homeassistant.config_entries import ConfigEntries, ConfigEntry, ConfigEntryState
from homeassistant.core import HomeAssistant
from homeassistant.helpers import (
    area_registry, device_registry, entity_registry, floor_registry, frame,
    issue_registry, label_registry,
)

from custom_components.faber_skypad import const, fan


class TimerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        Path(directory.name, "custom_components").symlink_to(
            Path(__file__).resolve().parents[1] / "custom_components"
        )
        hass = self.hass = HomeAssistant(directory.name)
        loader.async_setup(hass)
        frame.async_setup(hass)
        hass.config.skip_pip = True
        hass.config_entries = ConfigEntries(hass, {})
        await hass.config_entries.async_initialize()
        device_registry.async_setup(hass)
        for registry in (area_registry, device_registry, entity_registry,
                         floor_registry, label_registry, issue_registry):
            await registry.async_load(hass, load_empty=True)
        self.entry = ConfigEntry(
            domain=const.DOMAIN, data={const.CONF_REMOTE_ENTITY: "remote.fake"},
            title="Test", source="user", version=2, minor_version=1,
            unique_id=None, options={}, discovery_keys={}, subentries_data=[],
        )
        await hass.config_entries.async_add(self.entry)
        self.assertEqual(self.entry.state, ConfigEntryState.LOADED)
        self.addAsyncCleanup(self.unload)
        self.commands = []

        async def record(call):
            self.commands.extend(call.data["command"])

        hass.services.async_register("remote", "send_command", record)
        self.enterContext(patch.object(fan, "DEFAULT_DELAY", 0))
        self.timers = []
        # Capture deadlines so even already queued callbacks can be replayed.
        def schedule(hass, delay, action):
            timer = unittest.mock.Mock()
            timer.action = action
            self.timers.append(timer)
            return timer

        self.enterContext(patch.object(fan, "async_call_later", schedule))
        await self.call("switch", "turn_on")
        await self.call("fan", "turn_on")
        await self.call("fan", "turn_off")
        self.assertEqual(self.hass.states.get("binary_sensor.faber_skypad_timer_active").state, "on")
        self.commands.clear()
        self.deadline = self.timers[-1]

    async def unload(self):
        if self.entry.state == ConfigEntryState.LOADED:
            self.assertTrue(await self.hass.config_entries.async_unload(self.entry.entry_id))

    async def call(self, domain, service, **kwargs):
        entity = f"{domain}.faber_skypad"
        if domain == "switch":
            entity += "_automatic_timer"
        await self.hass.services.async_call(
            domain, service, {"entity_id": entity, **kwargs}, blocking=True
        )

    async def test_expiry(self):
        await self.deadline.action(None)
        self.assertEqual(self.commands, ["b64:" + const.CMD_TURN_ON_OFF])
        self.assertEqual(self.hass.states.get("binary_sensor.faber_skypad_timer_active").state, "off")

    async def test_resume(self):
        await self.call("fan", "turn_on")
        self.deadline.assert_called_once()
        self.assertEqual(self.commands, [])
        self.assertEqual(self.hass.states.get("fan.faber_skypad").attributes["percentage"], 33)
        await self.deadline.action(None)
        self.assertEqual(self.commands, [])

    async def test_speed(self):
        await self.call("fan", "set_percentage", percentage=66)
        self.assertEqual(self.commands, ["b64:" + const.CMD_INCREASE])
        self.deadline.assert_called_once()

    async def test_boost(self):
        await self.call("fan", "set_preset_mode", preset_mode=const.PRESET_BOOST)
        self.assertEqual(self.commands, ["b64:" + const.CMD_BOOST])
        first = self.timers[-1]
        await self.call("fan", "set_preset_mode", preset_mode=const.PRESET_BOOST)
        first.assert_called_once()
        first.action(None)
        self.assertEqual(self.hass.states.get("fan.faber_skypad").attributes["preset_mode"], const.PRESET_BOOST)
        self.timers[-1].action(None)
        self.assertIsNone(self.hass.states.get("fan.faber_skypad").attributes.get("preset_mode"))

    async def test_unload(self):
        await self.unload()
        self.deadline.assert_called_once()
        await self.deadline.action(None)
        self.assertEqual(self.commands, [])

    async def test_unload_boost(self):
        await self.call("fan", "set_preset_mode", preset_mode=const.PRESET_BOOST)
        boost = self.timers[-1]
        await self.unload()
        boost.assert_called_once()
        boost.action(None)

    async def test_unload_while_deadline_waits_for_lock(self):
        runtime = self.hass.data[const.DOMAIN][self.entry.entry_id]["runtime_data"]
        async with runtime.fan_entity._command_lock:
            waiting = asyncio.create_task(self.deadline.action(None))
            await asyncio.sleep(0)
            self.assertFalse(waiting.done())
            await self.unload()
            self.assertTrue(waiting.cancelled())
        self.assertEqual(self.commands, [])

    async def test_old_deadline_during_new_run_on(self):
        await self.call("fan", "turn_on")
        await self.call("fan", "turn_off")
        await self.deadline.action(None)
        self.assertEqual(self.commands, [])
        await self.timers[-1].action(None)
        self.assertEqual(self.commands, ["b64:" + const.CMD_TURN_ON_OFF])
