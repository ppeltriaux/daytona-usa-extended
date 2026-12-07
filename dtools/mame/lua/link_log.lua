-- Log a linked cabinet's select and link state, one line per frame from DAYTONA_LINK_FROM (default 500):
--   L <frame> <select state> <course id> <votes 0x501b03> <cabinets 0x540027> <link 0x540000> <car choice>
-- select state the select's state byte (0x62(g13), g13 = 0x504380), course id 0x501460 (as dir_log.lua reads them),
-- car choice the byte at DAYTONA_LINK_CAR_ADDR (hex; course.CAR_CHOICE_RAM), 0 when unset.
-- With DAYTONA_LINK_SPARE ("1a,33,...": record offsets, hex) a ninth field: how many of those bytes are not 0 in
-- this cabinet's record and the eight received ones (0x540c00 + 0x40 * (0..8)) at the frame's end.
-- With DAYTONA_LINK_CHOICES set, a second line per frame (decimal), the patch's three record bytes 0x33-0x35 (car,
-- direction, select state: dtools/arcade/link.py CHOICES) of this cabinet's record and of its copy of the other
-- cabinet's (0x540c40, slot 0 of a pair):
--   C <frame> <own car> <own dir> <own state> <other car> <other dir> <other state>
-- With DAYTONA_LINK_CARS set, a line per frame (lists hex; a car's detail lists are its words +0x80 +0x7c +0x78
-- +0x74, near first):
--   V <frame> <own position 0x501088> <own body list> <own speed> <own four detail lists> <other's struct>
--     <its body list> <its speed> <its four detail lists> <field near>
-- field near: the +0x80 of the first struct whose ident is the cabinets in the game (at least 1): the first car that
-- is no cabinet's; 0 when none.
-- own car: the one the pointer at 0x501220 names (0 0 when it names none; measured: always struct 0); a body list
-- is a car's word +0x14, the speed its +0x18 (s32); car k is the 0x300-byte struct at 0x505180 + 0x300 * k. The
-- other cabinet's car (two cabinets in the game): the first struct from 1 whose ident (+0x4) is the other position
-- (1 - own), as its index and body list; 0 0 when there is none.
-- With DAYTONA_LINK_DUMP ("frame:hexaddr:length,..."), at that frame's end a line per entry:
--   D <frame> <address, hex> <the bytes, hex>
-- With DAYTONA_LINK_WRITES set, a line per write (from DAYTONA_LINK_FROM on) to the first car struct's (0x505180, the
-- own car on both cabinets: stage 1's trace) body list (+0x14) and four detail lists (+0x74 to +0x83), the written
-- word and the instruction's address (the i960's ip as the tap runs), all hex:
--   W <frame> <offset in the struct> <word> <ip>
-- The log is flushed every 60 frames and closed at the machine's stop.
local path = os.getenv("DAYTONA_LINK_LOG")
local from = tonumber(os.getenv("DAYTONA_LINK_FROM") or "500")
local car = tonumber(os.getenv("DAYTONA_LINK_CAR_ADDR") or "", 16)
local mem = manager.machine.devices[":maincpu"].spaces["program"]
local out = assert(io.open(path, "w"))
local spare
if os.getenv("DAYTONA_LINK_SPARE") then
  spare = {}
  for o in string.gmatch(os.getenv("DAYTONA_LINK_SPARE"), "%x+") do spare[#spare + 1] = tonumber(o, 16) end
end
local choices = os.getenv("DAYTONA_LINK_CHOICES")
local cars = os.getenv("DAYTONA_LINK_CARS")
local dumps = {}
for entry in string.gmatch(os.getenv("DAYTONA_LINK_DUMP") or "", "[^,]+") do
  local f, a, l = string.match(entry, "^(%d+):(%x+):(%d+)$")
  if not f then error("bad DAYTONA_LINK_DUMP entry: " .. entry) end
  dumps[#dumps + 1] = {tonumber(f), tonumber(a, 16), tonumber(l)}
end
local n = 0
if os.getenv("DAYTONA_LINK_WRITES") then
  local ip = manager.machine.devices[":maincpu"].state["ip"]
  local function tap(lo, hi, name)
    return mem:install_write_tap(lo, hi, name, function(offset, data, mask)
      if n >= from and mask == 0xffffffff then
        out:write(string.format("W %d %x %x %x\n", n, offset - 0x505180, data, ip.value))
      end
      return data
    end)
  end
  -- kept in globals: a collected tap is removed; one tap per range (geo_sample.lua)
  link_log_taps = {tap(0x505194, 0x505197, "link_log_body"), tap(0x5051f4, 0x505203, "link_log_lists")}
end
emu.register_frame_done(function()
  n = n + 1
  if n < from then return end
  out:write(string.format("L %d %d %d %d %d %d %d", n, mem:read_u8(0x504380 + 0x62), mem:read_u8(0x00501460),
    mem:read_u8(0x00501b03), mem:read_u8(0x00540027), mem:read_u8(0x00540000), car and mem:read_u8(car) or 0))
  if spare then
    local c = 0
    for slot = 0, 8 do
      for _, o in ipairs(spare) do
        if mem:read_u8(0x540c00 + 0x40 * slot + o) ~= 0 then c = c + 1 end
      end
    end
    out:write(string.format(" %d", c))
  end
  out:write("\n")
  if choices then
    out:write(string.format("C %d %d %d %d %d %d %d\n", n, mem:read_u8(0x540c33), mem:read_u8(0x540c34),
      mem:read_u8(0x540c35), mem:read_u8(0x540c73), mem:read_u8(0x540c74), mem:read_u8(0x540c75)))
  end
  if cars then
    local function lists(c)
      return string.format("%x %x %x %x", mem:read_u32(c + 0x80), mem:read_u32(c + 0x7c), mem:read_u32(c + 0x78),
        mem:read_u32(c + 0x74))
    end
    local function s32(v) if v >= 0x80000000 then return v - 0x100000000 end return v end
    local own = mem:read_u32(0x501220)
    local body, speed, own_lists = 0, 0, "0 0 0 0"
    if own >= 0x505180 and own < 0x505180 + 0x300 * 44 then
      body, speed, own_lists = mem:read_u32(own + 0x14), s32(mem:read_u32(own + 0x18)), lists(own)
    end
    local pos, k, other, other_speed, other_lists = mem:read_u8(0x501088), 0, 0, 0, "0 0 0 0"
    local in_game = mem:read_u8(0x540027)
    if in_game == 2 and pos < 2 then
      for i = 1, 43 do
        local c = 0x505180 + 0x300 * i
        if mem:read_u8(c + 4) == 1 - pos then
          k, other, other_speed, other_lists = i, mem:read_u32(c + 0x14), s32(mem:read_u32(c + 0x18)), lists(c)
          break
        end
      end
    end
    local field = 0
    for i = 0, 43 do
      local c = 0x505180 + 0x300 * i
      if mem:read_u8(c + 4) == math.max(in_game, 1) then field = mem:read_u32(c + 0x80) break end
    end
    out:write(string.format("V %d %d %x %d %s %d %x %d %s %x\n", n, pos, body, speed, own_lists, k, other,
      other_speed, other_lists, field))
  end
  for _, d in ipairs(dumps) do
    if d[1] == n then
      local hex = {}
      for i = 0, d[3] - 1 do hex[#hex + 1] = string.format("%02x", mem:read_u8(d[2] + i)) end
      out:write(string.format("D %d %x %s\n", n, d[2], table.concat(hex)))
    end
  end
  if n % 60 == 0 then out:flush() end
end)
link_log_stop = emu.add_machine_stop_notifier(function() out:close() end)   -- kept: a dropped handle is collected
