"""Read small windows of a cloud-optimised GeoTIFF over HTTP range requests.

Standard library only. Handles classic TIFF and BigTIFF, uncompressed, LZW and
Deflate tiles, predictors 1 to 3, 8- to 32-bit single-band data, tiles or strips.
A map of the whole planet can then be sampled around one point by fetching a few
hundred kilobytes instead of the file.
"""
import struct, zlib, urllib.request, math, sys, time, collections

UA = {"User-Agent": "mosquitomap-validation"}
NBYTES = 0
NREQ = 0

def rng(url, start, length):
    global NBYTES, NREQ
    req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={start}-{start+length-1}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        b = r.read()
    NBYTES += len(b); NREQ += 1
    return b

TYPES = {1:('B',1),2:('c',1),3:('H',2),4:('I',4),5:('II',8),6:('b',1),7:('B',1),8:('h',2),9:('i',4),10:('ii',8),11:('f',4),12:('d',8),16:('Q',8),17:('q',8),18:('Q',8)}

class Tiff:
    def __init__(self, url, head=65536):
        self.url = url
        self.buf = rng(url, 0, head)
        bo = self.buf[:2]
        self.e = '<' if bo == b'II' else '>'
        magic = struct.unpack(self.e+'H', self.buf[2:4])[0]
        self.big = magic == 43
        if self.big:
            off = struct.unpack(self.e+'Q', self.buf[8:16])[0]
        else:
            off = struct.unpack(self.e+'I', self.buf[4:8])[0]
        self.ifds = []
        while off:
            ifd, off = self._ifd(off)
            self.ifds.append(ifd)

    def _get(self, off, n):
        if off + n <= len(self.buf):
            return self.buf[off:off+n]
        return rng(self.url, off, n)

    def _ifd(self, off):
        e = self.e
        if self.big:
            n = struct.unpack(e+'Q', self._get(off, 8))[0]; esz = 20; p = off+8
        else:
            n = struct.unpack(e+'H', self._get(off, 2))[0]; esz = 12; p = off+2
        raw = self._get(p, n*esz + (8 if self.big else 4))
        tags = {}
        for i in range(n):
            ent = raw[i*esz:(i+1)*esz]
            if self.big:
                tag, typ, cnt = struct.unpack(e+'HHQ', ent[:12]); val = ent[12:20]; inl = 8
            else:
                tag, typ, cnt = struct.unpack(e+'HHI', ent[:8]); val = ent[8:12]; inl = 4
            fmt, sz = TYPES[typ]
            tot = sz*cnt
            if tot <= inl:
                tags[tag] = ('inline', typ, cnt, val[:tot])
            else:
                o = struct.unpack(e+('Q' if self.big else 'I'), val)[0]
                tags[tag] = ('offset', typ, cnt, o)
        nxt = struct.unpack(e+('Q' if self.big else 'I'), raw[n*esz:])[0]
        return tags, nxt

    def val(self, ifd, tag, default=None, idx=None, count=1):
        """Return tag values; idx/count fetch a slice of a long array without reading it all."""
        if tag not in ifd: return default
        kind, typ, cnt, v = ifd[tag]
        fmt, sz = TYPES[typ]
        per = len(fmt)
        if idx is None:
            data = v if kind == 'inline' else self._get(v, sz*cnt)
            if typ == 2: return data.rstrip(b'\0').decode('latin1')
            out = struct.unpack(self.e + fmt[0]*(cnt*per), data)
            return out
        if kind == 'inline':
            out = struct.unpack(self.e + fmt[0]*(cnt*per), v)
            return out[idx:idx+count]
        data = self._get(v + idx*sz, sz*count)
        return struct.unpack(self.e + fmt[0]*(count*per), data)

def lzw_decode(data):
    # streaming bit reader version to avoid giant ints
    out = bytearray(); table = [bytes([i]) for i in range(256)] + [b'', b'']
    bits = 9; prev = None; acc = 0; nacc = 0; it = iter(data)
    for byte in it:
        acc = (acc << 8) | byte; nacc += 8
        while nacc >= bits:
            code = (acc >> (nacc - bits)) & ((1 << bits) - 1); nacc -= bits; acc &= (1 << nacc) - 1
            if code == 256:
                del table[258:]; bits = 9; prev = None; continue
            if code == 257: return bytes(out)
            if prev is None: entry = table[code]
            elif code < len(table):
                entry = table[code]; table.append(prev + entry[:1])
            else:
                entry = prev + prev[:1]; table.append(entry)
            out += entry; prev = entry
            n = len(table)
            if n == 511: bits = 10
            elif n == 1023: bits = 11
            elif n == 2047: bits = 12
    return bytes(out)

def describe(t, i=0):
    ifd = t.ifds[i]
    g = lambda tag, d=None: t.val(ifd, tag, d)
    info = dict(width=g(256)[0], height=g(257)[0], bits=g(258), comp=g(259,(1,))[0], spp=g(277,(1,))[0],
                tw=(g(322) or (None,))[0], th=(g(323) or (None,))[0], rps=(g(278) or (None,))[0],
                pred=g(317,(1,))[0], fmt=g(339,(1,))[0], scale=g(33550), tie=g(33922), nodata=g(42113),
                ntiles=ifd.get(324,(0,0,0,0))[2], nstrips=ifd.get(273,(0,0,0,0))[2], planar=g(284,(1,))[0])
    return info

def read_tile(t, ifd, info, tx, ty):
    if info['tw']:
        across = -(-info['width']//info['tw'])
        idx = ty*across + tx
        off = t.val(ifd, 324, idx=idx)[0]; cnt = t.val(ifd, 325, idx=idx)[0]
        tw, th = info['tw'], info['th']
    else:
        idx = ty
        off = t.val(ifd, 273, idx=idx)[0]; cnt = t.val(ifd, 279, idx=idx)[0]
        tw, th = info['width'], info['rps']
    if cnt == 0: return None, tw, th
    raw = rng(t.url, off, cnt)
    c = info['comp']
    if c in (8, 32946): raw = zlib.decompress(raw)
    elif c == 5: raw = lzw_decode(raw)
    elif c != 1: raise NotImplementedError(f"compression {c}")
    bits = info['bits'][0]; bps = bits//8
    if info['pred'] == 2:
        b = bytearray(raw)
        if bps == 1:
            for r in range(th):
                o = r*tw
                for x in range(1, tw): b[o+x] = (b[o+x] + b[o+x-1]) & 255
            raw = bytes(b)
        else:
            code = {2:'H',4:'I'}[bps]
            vals = list(struct.unpack(t.e+code*(len(raw)//bps), raw)); m = (1 << bits)-1
            for r in range(th):
                o = r*tw
                for x in range(1, tw): vals[o+x] = (vals[o+x] + vals[o+x-1]) & m
            raw = struct.pack(t.e+code*len(vals), *vals)
    elif info['pred'] == 3:
        b = bytearray(raw); rowlen = tw*bps; out = bytearray(len(b))
        for r in range(th):
            o = r*rowlen
            for x in range(1, rowlen): b[o+x] = (b[o+x] + b[o+x-1]) & 255
            for x in range(tw):
                for k in range(bps):
                    out[o + x*bps + (bps-1-k if t.e == '<' else k)] = b[o + k*tw + x]
        raw = bytes(out)
    fmt = info['fmt']
    code = {(1,8):'B',(1,16):'H',(2,16):'h',(3,32):'f',(3,64):'d',(1,32):'I',(2,32):'i',(2,8):'b'}[(fmt,bits)]
    n = len(raw)//bps
    return struct.unpack(t.e+code*n, raw), tw, th
