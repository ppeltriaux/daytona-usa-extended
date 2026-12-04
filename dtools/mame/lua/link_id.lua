-- A linked cabinet (dtools/mame/pair.py): hold the link setting (0x5fe588: 1 master, 2 slave) at DAYTONA_LINK_ID
-- until the game has set the link board up (it reads the setting once, in frames 173-174), then run
-- DAYTONA_LINK_SCRIPT (autoplay.lua for the tests). Runs link_log.lua when DAYTONA_LINK_LOG is set (see there).
-- DAYTONA_LINK_POKE ("frame:hexaddr:value,..."): at the end of each named frame that byte is written, once.
local id = tonumber(os.getenv("DAYTONA_LINK_ID") or "")
if id ~= 1 and id ~= 2 then error("DAYTONA_LINK_ID must be 1 (master) or 2 (slave)") end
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
  if frame <= 172 then mem:write_u8(0x005fe588, id) end
  for _, p in ipairs(pokes[frame] or {}) do mem:write_u8(p[1], p[2]) end
end)
local lua_dir = os.getenv("DAYTONA_LUA_DIR")
if os.getenv("DAYTONA_LINK_LOG") then dofile(lua_dir .. "/link_log.lua") end
local script = os.getenv("DAYTONA_LINK_SCRIPT")
if script and script ~= "" then dofile(script) end
