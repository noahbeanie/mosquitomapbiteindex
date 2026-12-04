"""Unit tests for Open-Meteo commercial routing and API key redaction."""
from __future__ import annotations

import os
import unittest
from unittest import mock

from mosquitomap import openmeteo


class TestOpenMeteoCommercial(unittest.TestCase):
    def test_public_tier_when_no_key(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("OPEN_METEO_API_KEY", None)
            os.environ.pop("OPEN_METEO_ARCHIVE_COMMERCIAL", None)
            with mock.patch.object(openmeteo, "_ENV_LOADED", True):
                self.assertIsNone(openmeteo.api_key())
                url, params = openmeteo.prepare_request(openmeteo.FORECAST_URL, {"latitude": 25.7})
                self.assertEqual(url, openmeteo.FORECAST_URL)
                self.assertNotIn("apikey", params)

    def test_standard_commercial_routes_forecast_only(self):
        with mock.patch.dict(os.environ, {"OPEN_METEO_API_KEY": "test_secret_key_12345"}, clear=False):
            os.environ.pop("OPEN_METEO_ARCHIVE_COMMERCIAL", None)
            url, params = openmeteo.prepare_request(openmeteo.FORECAST_URL, {"latitude": 25.7})
            self.assertEqual(url, openmeteo.CUSTOMER_FORECAST_URL)
            self.assertEqual(params["apikey"], "test_secret_key_12345")

            arch_url, arch_params = openmeteo.prepare_request(openmeteo.ARCHIVE_URL, {"latitude": 25.7})
            self.assertEqual(arch_url, openmeteo.ARCHIVE_URL)
            self.assertNotIn("apikey", arch_params)

    def test_pro_commercial_routes_archive_too(self):
        with mock.patch.dict(
            os.environ,
            {"OPEN_METEO_API_KEY": "test_secret_key_12345", "OPEN_METEO_ARCHIVE_COMMERCIAL": "1"},
            clear=False,
        ):
            arch_url, arch_params = openmeteo.prepare_request(openmeteo.ARCHIVE_URL, {"latitude": 25.7})
            self.assertEqual(arch_url, openmeteo.CUSTOMER_ARCHIVE_URL)
            self.assertEqual(arch_params["apikey"], "test_secret_key_12345")

    def test_redact_key_strips_param_and_raw_value(self):
        with mock.patch.dict(os.environ, {"OPEN_METEO_API_KEY": "AbCdEf1234567890"}, clear=False):
            msg = "Error at https://customer-api.open-meteo.com/v1/forecast?latitude=25&apikey=AbCdEf1234567890&tz=auto (AbCdEf1234567890)"
            redacted = openmeteo.redact_key(msg)
            self.assertNotIn("AbCdEf1234567890", redacted)
            self.assertIn("apikey=REDACTED", redacted)


if __name__ == "__main__":
    unittest.main()
