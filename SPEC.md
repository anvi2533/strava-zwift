## Goal
Pull my Strava rides, let me focus on one of them. If the ride involves segments, let me focus on one of them. If there are several efforts on the same segment for this ride, let me choose if I want to see all of them or an average of all efforts. Let me compare with other rides and efforts. I want to analyze where in the segment I'm slower or faster than a reference ride/effort.

## Scope
I'm only interested in time and location right now, i.e. speed. I want to compare average efforts for one segment and see where I need to improve to beat my PR.

From M7, the segment analysis also covers power, heart rate and cadence along the segment, around it, and against a baseline (see "Segment analysis" under Decisions).

Out of scope for now: a database, deployment, multi-user support.

## Inputs and Outputs
- Source: the Strava API. Client ID and secret are in the untracked `.env` file; tokens are in the untracked `.strava_token.json`.
- Cache: every API response is stored in the untracked `data/` folder (`data/strava/<activity_id>.json` for rides). Read the cache before calling the API.
- Comparison pool: only rides already cached in `data/strava/`. The one exception is the reference PR effort (see Decisions).
- Output: an interactive Streamlit app.

## Constraints
- Streamlit for presentation and interaction; pandas for data transformation.
- Strava rate limits: 100 reads per 15 minutes and 1,000 per day. Loading a new ride costs 2 calls (details and streams). The app must never re-fetch a ride that is already cached.
- I have a Strava subscription, so subscription-only endpoints (e.g. segment efforts, PR stats) may be used.
- Build on the existing code: `src/strava_zwift/strava_api.py` (auth, `StravaClient`, caching, `load_ride`, `load_rides`, `activities_frame`, `points_frame`, `efforts_frame`) and `src/strava_zwift/load_ride.py`.

## Decisions
- **Aligning efforts:** resample every effort by distance along the segment, in 10 m steps from the segment start. At each step, interpolate the elapsed time since the segment start.
- **Average effort:** the mean elapsed time at each 10 m step across the selected efforts.
- **Where faster or slower:** a time-gap chart. The x-axis is distance along the segment (m); the y-axis is the gap to the reference in seconds (effort time minus reference time; negative means ahead). The gap's slope shows where time is lost or gained.
- **Average reference:** when "Rides" is chosen, the reference is an average too: a downloaded ride's efforts on the segment, averaged the same way. It defaults to the ride with the best average; any downloaded ride's average can be chosen instead.
- **Previous rides:** an option adds my 3 most recent downloaded rides on the segment before the viewed ride, as dashed lines in both the time chart and the gap chart, to show progress day by day. In Rides mode each ride's average is shown, otherwise its best effort.
- **Heart rate:** HR at the start and end of each effort comes from the HR stream already downloaded with each ride (no extra API calls). Readings of 0 are sensor dropouts; the nearest valid reading within 5 s is used, otherwise it shows as "–". It follows the mode: one row per effort under "Efforts", the mean start and end under "Rides", plus a row per previous ride when those are shown.
- **Power across rides:** for the selected segment, every downloaded ride's efforts are compared on power and pacing, all from streams already downloaded (no API calls): average power and W/kg, entry speed at the start line, mean power in the 30 s before it, mean power in each part of the segment (when it is split), the fade from the first to the last effort (power in %, time in s), and the rest from the end of one effort to the start of the next. The parts come from the viewed ride's first effort, so every ride is compared on the same stretches. A "Split into" filter offers:
  - **Terrain (up to 4 parts), the default:** the smoothed grade (over 50 m) is cut where it changes most, into parts of even grade (least squares, by dynamic programming). Parts are added while the current ones still hide grade changes of more than 1% RMS, up to 4 parts, each at least 12% of the segment. Each part is labelled by its average grade: flat (under ±2%), uphill (2–6%), steep (6% or more) or downhill (−2% or less), and neighbours with the same label are joined. A segment without elevation is one part.
  - **No split:** the whole segment only, with no part panels and no shading in the profile.
  A profile chart shows the segment's elevation from the viewed ride, with each part shaded (terrain parts coloured by kind: flat green, uphill orange, steep red, downhill blue) and the 50 m grade on a second axis, so the split can be checked by eye.
  W/kg uses a rider weight set in the sidebar (Strava's ride data has no weight).
- **Focus on parts:** below the across-rides charts, a multiselect picks parts of the segment (the terrain parts, or the whole segment with "No split"). Each chosen part gets a chart of the viewed ride's speed, power, cadence and heart rate from before the part to after it: over distance along the segment on the left (part shaded; power and cadence smoothed over 5 s), and the mean before, during and after as dots joined by lines on the right (means of every second, so time averages). Before and after are half the part's length either side, at least 100 m, and may reach outside the segment. Each effort's distance is counted from its own start line. It follows the Efforts / Rides toggle (one line per effort, or the ride average) and W / W/kg. HR readings of 0 are dropouts and skipped.
- **Reference:** defaults to my all-time PR on the segment, found through Strava's PR stats for the segment. If the PR's ride isn't cached, fetch it (2 calls) and cache it. I can instead choose any effort on the same segment from the cached rides.
- **Ride list:** all ride types (outdoor and Zwift), not only `VirtualRide`. The recent-rides list is cached and refreshed at most once per hour or by a "Refresh" button.
- **Zwift map background:** the Watopia map image `maps/watopia-DDvPRN-z.png` (8192×6144, git-ignored), calibrated by `maps/watopia.json`. That file holds the image bounds (north -11.62597, west 166.87747, south -11.74087, east 167.03255), taken from ZwiftMap's world definition. Pixel position is linear in lat/lon: `x = (lon - west) / (east - west) * width`, `y = (north - lat) / (north - south) * height`. The map background colour is `#0884e2`.
- **Other backgrounds:** outdoor rides use OpenStreetMap tiles. Zwift rides outside Watopia fall back to OpenStreetMap tiles until a map image for that world is added.
- **Segment analysis (M7):** replaces everything below the segment info: the effort time chart, the heart-rate table, "Compared with a reference", "Across rides" and "Focus on parts". These earlier decisions still hold: aligning efforts, the average effort, the PR lookup under "Reference", and the terrain split and profile chart under "Power across rides".
  - **Split:** "No split" (the default) or "Sections". Sections uses the terrain split as in M6. Tiles, like the other options, pick one section; the first is chosen by default.
  - **Effort / Average:** shown when the segment has 2 or more efforts in the viewed ride. "Average" is the default and draws the mean of the ride's efforts at each 10 m step. "Effort" draws every effort of the ride, one line each.
  - **Metric:** Speed (km/h, the default), Power (W), HR (bpm), Cadence (rpm) or Time gap (s). Power and cadence are smoothed over 5 s. HR readings of 0 are dropouts and skipped. Time gap is elapsed time since the start of the segment or section minus the baseline's (positive = behind). It is 0 at that start.
  - **Chart:** one chart for the chosen section, or for the whole segment with "No split". The x-axis is the distance from the segment start (m), from 300 m before the section or segment to 300 m after it. The window may reach outside the segment and stops where the ride's data stops. Each effort's distance is counted from its own start line, and the section or segment is shaded. Above each chart, one line names the section and gives the mean of this ride (or its average) against the baseline, with the difference. For Time gap, it gives the gap at the end of the section.
  - **Lines:** this ride in blue (shades of blue per effort under "Effort"), the baseline dashed in dark grey, and recent rides as thin light-grey lines. A legend above the charts names them.
  - **Baseline (sidebar):** "PR" (the default) or "90-day PR". "Best" is always judged on the whole segment, even when a section is shown.
    - Under "Effort", PR is my all-time PR effort (as under "Reference"). The 90-day PR is my best effort in the 90 days before the viewed ride, found with Strava's segment efforts endpoint filtered by date (1 call). The response is cached in `data/strava_segments/` (next to the PR lookup), keyed by segment and date window. If that effort's ride isn't downloaded, fetch it once (2 calls).
    - Under "Average", the baseline is the downloaded ride with the best average time on the segment: of all time for "PR", or within the 90 days before the viewed ride for "90-day PR". No API calls (averages need every effort's stream).
    - If no baseline is found, the charts show no baseline and a caption says why.
  - **Recent rides (sidebar):** a slider k from 0 to 10, default 0. It adds the k most recent downloaded rides on the segment before the viewed ride. Under "Effort" each of those rides adds one line per effort (3 efforts × k = 2 → 6 lines). Under "Average" each adds one line. This replaces the "Show my 3 previous rides" checkbox.
  - **Segment default:** the first segment in "Segments on this ride" is ticked (shown checked in the table) when a ride opens. Unticking it leaves no segment selected.
  - **Map segments:** only the selected segment is drawn (every effort of it in the ride), as an orange line (`#e8652b`) with a light edge and the same solid orange dot at both ends. The gap to the reference is in the hover text; the green-to-red gap colours of M5 are dropped. On Zwift maps the white ride line is not drawn, since the map shows the roads, and the map image is faded to 60% over white (the background colour too) so the segment stands out. OpenStreetMap keeps the white ride line.
  - **Map switch:** a "Show map" switch above the map, off by default, shows or hides the map and its caption. The choice is kept when another ride or segment is picked.
  - **Segment profile:** with a segment selected, the profile chart of M6 (elevation and 50 m grade over distance, shaded into the suggested terrain sections) shows under a "Show segment profile" switch, on by default, which sits under the "Show map" switch (and under the map when it is shown), above the segment info. The choice is kept like the map's. The profile no longer depends on "Split".
  - **Removed:** the reference selector and its worst-stretch shading, the W / W/kg toggle and the rider weight in the sidebar, the across-rides small multiples and numbers table, the part focus charts, and the HR table. Library code and tests used only by them are removed too.

## Architecture sketch
- `strava_api.py` (exists): auth, API client, cache, ride and effort frames. Extend with: recent-rides listing with an hourly cache; segment PR lookup.
- `segments.py`: cut a segment's points out of a ride (using the effort start and end indices); resample by distance; average efforts; compute the time gap against a reference.
- `analysis.py` (M7): each metric from 300 m before to 300 m after a section, ride averages, time gap, best average ride.
- `terrain.py`: the elevation profile and the terrain split (was `power.py` in M6).
- `maps.py`: choose the background (Watopia image or OpenStreetMap); convert lat/lon to image coordinates from the calibration; draw routes and segment highlights.
- `app.py`: the Streamlit UI only. All logic lives in the modules above so it can be tested without Streamlit.
- `tests/`: pytest tests using fixtures built from cached JSON. No network access.

## Milestones
Each milestone is done on its own branch and is finished when every acceptance criterion holds and `uv run pytest` passes.

### M1: Ride picker and map
- `uv run streamlit run app.py` starts the app with no errors.
- A select box lists my 5 most recent rides (name, date, distance), with the latest selected by default. An "Other ride…" option lets me pick any cached ride or enter an activity ID.
- Each selected ride is drawn on the correct background: Watopia rides on the Watopia image, with the route aligned to the roads; other rides on OpenStreetMap.
- Restarting the app within an hour makes no API calls (the Strava rate-limit usage doesn't change).
- Tests: the background choice for a Watopia, a non-Watopia Zwift and an outdoor ride; lat/lon to image-coordinate conversion against the calibration points.

### M2: Segments on the ride
- The ride's segments are listed (name, distance, number of efforts in this ride), and each segment is highlighted on the map.
- Selecting a segment highlights it more strongly and shows a table of its efforts in this ride: effort number, elapsed time, average speed, and start position in the ride.
- Tests: cutting a segment out of a ride; a ride with repeated efforts (laps) on one segment produces one row per effort.

### M3: Efforts or rides (average)
- For a segment with 2 or more efforts, a toggle offers "Efforts" or "Rides (average of efforts within ride)".
- "Efforts" draws one elapsed-time-vs-distance line per effort. "Rides" draws a single line for the 10 m averaged effort.
- Tests: resampling at 10 m steps gives a monotonic time series; the average of two identical efforts equals the effort; efforts of slightly different recorded lengths still align.

### M4: Compare with a reference
- The reference defaults to my all-time PR on the segment, labelled with its date and time. A selector lets me choose another effort on the same segment from the cached rides.
- A time-gap chart shows the selection (a single effort, all efforts, or the average) against the reference over distance, with a zero line, and the final gap stated in seconds.
- The chart marks the 3 stretches of the segment where I lose the most time.
- Tests: the gap against itself is zero everywhere; a uniformly 10% slower effort gives a gap that grows steadily; the PR lookup uses the cache.

### M5: Ride overview against references
- An overview table lists every segment in the ride: my time (or average time), the reference time, the gap in seconds and percent, and the number of efforts. It can be sorted by gap.
- Ticking a row in the table is the only way to select a segment and open its M4 comparison. With no row ticked, the map shows every segment coloured by gap.
- The map colours each segment by its gap to the reference, from green (ahead) to red (behind).
- Tests: the overview has one row per segment and the gaps match the M4 calculation.

### M6: Power across rides
- With a segment selected, an "Across rides" section shows small multiples with one point per downloaded ride (oldest first) and one line per effort number: average power, entry speed, power in the 30 s before the line, power in each terrain part, the power and time fade, and the rest before each effort. The viewed ride is shaded. It follows the Efforts / Rides toggle: under "Rides" each ride's efforts are averaged into one line (and the rest is the mean rest between them); the fade is the same in both.
- A toggle shows power in W or W/kg; a "Split into" filter picks the terrain split (1 to 4 parts) or no split, and the part panels, the table and a profile chart of the segment with its parts shaded follow it. A table lists the numbers.
- Below, "Focus on parts" picks one or more parts; each gets speed, power, cadence and heart rate before, during and after the part, over distance and as phase means, following the Efforts / Rides toggle.
- Tests: part, lead-in and average power on synthetic efforts; one row per effort across rides with rest times; fade from the first to the last effort; averaging each ride's efforts; the terrain split on synthetic profiles (flat–climb–flat, a flat segment, at most 4 parts, same-kind neighbours joined, no elevation); the chart grid growing with the parts; the elevation profile; the profile chart shading each part, and nothing without a split; no part panels without a split; phase means and curves around a part (per effort from its own start, missing data before the ride, HR dropouts skipped, ride average).

### M7: Segment analysis
Replaces the M3, M4 and M6 views below the segment info (see "Segment analysis" under Decisions). Mock-up agreed in chat on 2026-12-31.
- The first segment is ticked by default. Below the segment info, "No split / Sections", "Effort / Average" and a metric choice (Speed, Power, HR, Cadence, Time gap) control one chart. The defaults are No split, Average and Speed.
- The chart shows the chosen metric over distance, from 300 m before to 300 m after the segment, with the segment shaded. With "Sections", one such chart per chosen section, in segment order, with the profile chart above the section picker.
- The sidebar offers the baseline ("PR" / "90-day PR") and "Recent rides" (0–10). The baseline follows the mode: the best effort under "Effort", the ride with the best average under "Average". Recent rides add one line per effort, or one per ride under "Average".
- The 90-day PR effort costs at most 3 API calls the first time and none after (cache).
- The old effort time chart, HR table, reference section, across-rides section, part focus and rider weight are gone, along with their unused code and tests.
- Tests: the chart window (300 m either side, past the segment ends, clipped at the start of the ride); per-metric curves and their average across efforts; time gap against itself is 0 everywhere and 0 at the section start; the baseline choice under Effort and Average and the 90-day window (from a cached segment-efforts fixture, no network); recent-ride line counts (k × efforts, or k); one chart per chosen section; the defaults.

## Notes
- `maps/` is git-ignored; the image and calibration stay local.
- The ZwiftMap bundle in `maps/Watopia - ZwiftMap_files/` also lists bounds for the other Zwift worlds, so more worlds can be added with their images later.
