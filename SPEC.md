## Goal
Pull my Strava rides, let me focus on one of them. If the ride involves segments, let me focus on one of them. If there are several efforts on the same segment for this ride, let me choose if I want to see all of them or an average of all efforts. Let me compare with other rides and efforts. I want to analyze where in the segment I'm slower or faster than a reference ride/effort.

## Scope
I'm only interested in time and location right now, i.e. speed. I want to compare average efforts for one segment and see where I need to improve to beat my PR.

Out of scope for now: HR beyond the start and end of efforts, watts, cadence, a database, deployment, multi-user support.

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
- **Average reference:** when "Average" is chosen, the reference is an average too: a downloaded ride's efforts on the segment, averaged the same way. It defaults to the ride with the best average; any downloaded ride's average can be chosen instead.
- **Previous rides:** an option adds my 3 most recent downloaded rides on the segment before the viewed ride, as dashed lines in both the time chart and the gap chart, to show progress day by day. In Average mode each ride's average is shown, otherwise its best effort.
- **Heart rate:** HR at the start and end of each effort comes from the HR stream already downloaded with each ride (no extra API calls). Readings of 0 are sensor dropouts; the nearest valid reading within 5 s is used, otherwise it shows as "–". It follows the mode: one row per effort under "All efforts", the mean start and end under "Average", plus a row per previous ride when those are shown.
- **Reference:** defaults to my all-time PR on the segment, found through Strava's PR stats for the segment. If the PR's ride isn't cached, fetch it (2 calls) and cache it. I can instead choose any effort on the same segment from the cached rides.
- **Ride list:** all ride types (outdoor and Zwift), not only `VirtualRide`. The recent-rides list is cached and refreshed at most once per hour or by a "Refresh" button.
- **Zwift map background:** the Watopia map image `maps/watopia-DDvPRN-z.png` (8192×6144, git-ignored), calibrated by `maps/watopia.json`. That file holds the image bounds (north -11.62597, west 166.87747, south -11.74087, east 167.03255), taken from ZwiftMap's world definition. Pixel position is linear in lat/lon: `x = (lon - west) / (east - west) * width`, `y = (north - lat) / (north - south) * height`. The map background colour is `#0884e2`.
- **Other backgrounds:** outdoor rides use OpenStreetMap tiles. Zwift rides outside Watopia fall back to OpenStreetMap tiles until a map image for that world is added.

## Architecture sketch
- `strava_api.py` (exists): auth, API client, cache, ride and effort frames. Extend with: recent-rides listing with an hourly cache; segment PR lookup.
- `segments.py`: cut a segment's points out of a ride (using the effort start and end indices); resample by distance; average efforts; compute the time gap against a reference.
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

### M3: All efforts or average
- For a segment with 2 or more efforts, a toggle offers "All efforts" or "Average".
- "All efforts" draws one elapsed-time-vs-distance line per effort. "Average" draws a single line for the 10 m averaged effort.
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

## Notes
- `maps/` is git-ignored; the image and calibration stay local.
- The ZwiftMap bundle in `maps/Watopia - ZwiftMap_files/` also lists bounds for the other Zwift worlds, so more worlds can be added with their images later.
