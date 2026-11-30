# GreenLeak

Zone-level detection of compressed-air leaks. TSYP14 IAS Challenge, Phase 2.

**Team:** Eya Bouebsa, Louay Brahim, Hiba Hassan, Aymen Ben Chaaben

## The problem

Compressed air is used by many machines in industry. When the pipes leak, the plant wastes 20-30 % of the air its compressor produces in poorly maintained systems. This costs electricity every hour.

Leaks are hard to find. They are small, the plant is noisy, and technicians search by hand for hours or days. When pressure drops at the machines, operators only raise the compressor pressure, which wastes even more energy.

## Our solution

GreenLeak helps the technician find the leaking zone quickly:

1. A pressure sensor shows a pressure drop on the dashboard.
2. The technician starts the check, and water fills a transparent tube that is empty in normal operation.
3. Air escaping from a leak makes bubbles in the water.
4. A camera detects the bubbles, and the dashboard shows the zone of the leak.

The repair is then faster, and the plant saves energy.

## Content of this repository

- **Dashboard (HTML):** shows the pressure and the leak zone.
- **Detection model (Python):** detects the air bubbles in the camera image.

## Report

The full description of the project is in the technical report.
