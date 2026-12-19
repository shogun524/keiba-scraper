// 12/13: ボートの通知(ntfy)。締切10分前になったレースで「イン飛びそう(危ない1号艇)」「穴党A・B」に当たるものを送る。
// 12/14: 「1号艇がAIでも新加速でも弱い」(AI1着率40%未満かつ新加速1位でない)も送る
// ページ(index.html)の中の判定の関数をそのまま使う(サイトの表示と同じ判定にするため)。
//   node scripts/notify.js out_site/index.html out_site/data.json notified_<日付>.json <ntfyのトピック>
const fs = require('fs'), https = require('https');
const [html, dataf, statef, topic] = process.argv.slice(2);
const src = fs.readFileSync(html, 'utf8').split('<script>').slice(1).map(s => s.split('</script>')[0]).join('\n');
global.D = JSON.parse(fs.readFileSync(dataf, 'utf8'));
var JC = {}, S = {}, ENT = {}, CACHE = {};
const fn = n => { const i = src.indexOf('function ' + n + '('); if (i < 0) return ''; let d = 0, j = src.indexOf('{', i); for (;; j++) { if (src[j] == '{') d++; if (src[j] == '}') { d--; if (!d) break; } } return src.slice(i, j + 1); };
eval(['W', 'joint', 'probs', 'oddsOf', 'mktOf', 'anaPick', 'anaOf', 'in1Of', 'pct', 'ksOf', 'ksWeakOf', 'isSG', 'headOf', 'ashiOf', 'himoOf', 'trustOf'].map(fn).join('\n'));
let sent = {}; try { sent = JSON.parse(fs.readFileSync(statef, 'utf8')); } catch (e) {}
const now = new Date(Date.now() + 9 * 3600e3), nm = now.getUTCHours() * 60 + now.getUTCMinutes();
const URL = 'https://shogun524.github.io/keiba-scraper/boat/';
const post = (o) => new Promise(r => { const b = Buffer.from(JSON.stringify(o)); const q = https.request({ host: 'ntfy.sh', path: '/', method: 'POST', headers: { 'Content-Type': 'application/json', 'Content-Length': b.length } }, res => { res.resume(); res.on('end', r); }); q.setTimeout(8000, () => { console.log('ntfy 時間切れ'); q.destroy(); r(); }); q.on('error', e => { console.log('ntfy', e.message); r(); }); q.end(b); });
(async () => {
  for (const R of D.races) {
    if (!R.dl) continue; const [h, m] = R.dl.split(':').map(Number), left = h * 60 + m - nm;
    if (left <= 0 || left > 10) continue;
    const key = R.j + '_' + R.r; if (sent[key]) continue;
    // 12/19: 展示タイムは出たのに展示後AIがまだ(オリ展待ち)なら、締切4分前までは待つ(AIの数字がオリ展で変わるため)
    if (left > 4 && R.boats.some(b => b.tj != null) && R.boats.every(b => b.qw == null)) continue;
    let I = null, A = null, KW = null; try { I = in1Of(R); } catch (e) {} try { A = anaOf(R); } catch (e) {} try { KW = ksWeakOf(R); } catch (e) {} let HD = null; try { HD = headOf(R); } catch (e) {} let AS = null; try { AS = ashiOf(R); } catch (e) {} let HM = null; try { HM = himoOf(R); } catch (e) {} let TR = null; try { TR = trustOf(R); } catch (e) {}
    const L = [];
    if (I && I.weak) L.push(`⚠イン飛びそう: 1号艇 ${I.b.nm}(${I.b.cls}) 1号艇での1着率${pct(I.b.rbw, 0)} AI${pct(I.p, 0)}`);
    if (I && I.favLose) L.push(`⚠人気のA級が負けそう: ${I.fb.b}号艇 ${I.fb.nm}(${I.fb.cls}) 負ける見込み${pct(1 - I.fp, 0)}`);
    if (AS) L.push(`⚠️SG・G1 1号艇の足・モーターが悪い: ${AS.F.join('・')}(${AS.F.length}/${AS.n}) AI${AS.p1 == null ? '-' : pct(AS.p1, 0)}`);
    if (HD) L.push(`🎯SG・G1 2〜6号艇が頭に来そう: ${HD.h.b}号艇 ${HD.h.nm} ${pct(HD.ph, 0)}(1号艇${pct(HD.p1, 0)})`);
    if (KW) L.push(`⚠1号艇(${KW.why})がAIでも新加速でも弱い: AI${pct(KW.p1, 0)} 新加速${KW.rk}位(1位は${KW.top.b}号艇 ${KW.top.nm})`);
    if (A && !A.skip && A.L.length) L.push(`🎯穴党${A.kind}: ${A.cutB.b}号艇を1着から外す 3連単${A.L.length}点${A.syn ? ' 合成' + A.syn.toFixed(1) + '倍' : ''}\n${A.L.join(' ')}`);
    // 12/16: 頭は固いのにヒモが荒れそう(展示後AIで頭の艇の1着率50%以上、残り5艇の3着内率がそろっている)。2・3着は広く
    // 12/17: 頭50〜60%のときだけ(頭が1着なら3連単3千円以上 35%／32%、万舟 4.9%／3.5%)。頭60%以上のヒモ混戦は中穴止まりなので送らない
    if (HM && HM.are && HM.post) L.push(`🔀ヒモ荒れ: 頭${HM.h.b}号艇 ${HM.h.nm || ''} ${pct(HM.ph, 0)}、ヒモが横並び → 頭が来れば3千円以上が3回に1回`);
    // 12/18: 信頼できる人気のA級(2〜6号艇)。2026年 3着内 81%(人気 73%)・1着 31〜34%(人気 25〜27%)
    if (TR) TR.forEach(o => L.push(`✅信頼できる人気のA級: ${o.x.b}号艇 ${o.x.nm}(${o.x.cls}) ${o.why} AIの3着内${pct(o.q3, 0)}(人気${pct(o.m3, 0)})・1着${pct(o.qw, 0)}(人気${pct(o.mw, 0)})`));
    if (!L.length) continue;
    // 12/17: 送った時刻と中身も残す(サイトのレースに「通知」のラベルを出すため。notified_<日付>.json をサイトにも置く)
    sent[key] = {t: String(now.getUTCHours()).padStart(2, '0') + ':' + String(now.getUTCMinutes()).padStart(2, '0'), L: L}; fs.writeFileSync(statef, JSON.stringify(sent));
    await post({ topic, title: `${R.v} ${R.r}R 締切${R.dl}(あと${left}分)`, message: L.join('\n'), click: `${URL}#j=${R.j}&r=${R.r}&t=ai`, tags: ['boat'] });
    console.log('通知', R.v, R.r, L.length);
  }
  fs.writeFileSync(statef, JSON.stringify(sent));
})();
