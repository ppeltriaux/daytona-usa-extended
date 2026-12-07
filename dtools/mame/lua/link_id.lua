-- A linked cabinet (dtools/mame/pair.py): hold the link setting (0x5fe588: 1 master, 2 slave) at DAYTONA_LINK_ID
-- until the game has set the link board up (it reads the setting once, in frames 173-174), then run
-- DAYTONA_LINK_SCRIPT (autoplay.lua for the tests). Runs link_log.lua when DAYTONA_LINK_LOG is set (see there).
-- DAYTONA_LINK_POKE ("frame:hexaddr:value,..."): at the end of each named frame that byte is written, once.
-- DAYTONA_CAR_NUMBER (0-7; dtools twin: one more per cabinet): written to the cabinet's car number (0x5fe604,
-- link.CAR_NUMBER, the boot's copy of the test-menu setting) while the link setting is held, for this session only;
-- the arcade's colour per seat (1: the blue Hornet, on both screens). dtools twin sets it only on a folder's first
-- start, then stores the number in the cabinet's EEPROM (twin.prepare_car_numbers). Left alone without it (the
-- tests' pairs).
local id = tonumber(os.getenv("DAYTONA_LINK_ID") or "")
if id ~= 1 and id ~= 2 then error("DAYTONA_LINK_ID must be 1 (master) or 2 (slave)") end
local number = os.getenv("DAYTONA_CAR_NUMBER")
if number then
  number = tonumber(number)
  if number == nil or number ~= math.floor(number) or number < 0 or number > 7 then
    error("DAYTONA_CAR_NUMBER must be 0 to 7")
  end
end
local mem = manager.machine.devices[":maincpu"].spaces["program"]
local pokes = {}
for entry in string.gmatch(os.getenv("DAYTONA_LINK_POKE") or "", "[^,]+") do
  local f, a, v = string.match(entry, "^(%d+):(%x+):(%d+)$")
  if not f or tonumber(v) > 255 then error("DAYTONA_LINK_POKE: bad entry '" .. entry .. "' (frame:hexaddr:value)") end
  f = tonumber(f)
  pokes[f] = pokes[f] or {}
  table.insert(pokes[f], {tonumber(a, 16), tonumber(v)})
end
local frame = 0
emu.register_frame_done(function()
  frame = frame + 1
  if frame <= 172 then
    mem:write_u8(0x005fe588, id)
    if number then mem:write_u8(0x005fe604, number) end
  end
  for _, p in ipairs(pokes[frame] or {}) do mem:write_u8(p[1], p[2]) end
end)
local lua_dir = os.getenv("DAYTONA_LUA_DIR")
if os.getenv("DAYTONA_LINK_LOG") then dofile(lua_dir .. "/link_log.lua") end
local script = os.getenv("DAYTONA_LINK_SCRIPT")
if script and script ~= "" then dofile(script) end
