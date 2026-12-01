"""Proses pendukung antarmuka cermin: gestur, suara, cuaca (ADR-17, usulan).

Setiap layanan adalah proses Python terpisah yang hanya berbicara lewat MQTT kontrak IPC 2.1.0.
Semua punya mode simulasi yang tidak membutuhkan kamera, mikrofon, kunci API, atau broker.
"""
