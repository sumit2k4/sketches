// Groth16 benchmark harness: node bench.mjs <name> <kind> <args...> [--noprove]
import { execSync } from "child_process";
import fs from "fs";
import * as snarkjs from "snarkjs";

const [name, kind, ...rest] = process.argv.slice(2);
const noprove = rest.includes("--noprove");
const args = rest.filter((a) => a !== "--noprove");
const sh = (c) => execSync(c, { stdio: ["ignore", "pipe", "pipe"], maxBuffer: 1 << 28 }).toString();

fs.mkdirSync("tmp", { recursive: true });
sh(`python gen.py ${kind} tmp/${name} ${args.join(" ")}`);
fs.copyFileSync(`tmp/${name}/c.circom`, `${name}.circom`);
const out = sh(`npx circom2 ${name}.circom --r1cs --wasm --O2 -l .`);
const nl = +out.match(/non-linear constraints: (\d+)/)[1];
const lin = +out.match(/linear constraints: (\d+)/g).pop().match(/(\d+)/)[1];
const res = { name, kind, args, constraints: nl, linear: lin };
if (!noprove) {
  let power = Math.max(12, Math.ceil(Math.log2(2 * (nl + lin + 200))));
  for (let p = power; p <= 18; p++) { if (fs.existsSync(`pot${p}.ptau`)) { power = p; break; } }
  const ptau = `pot${power}.ptau`;
  res.domain_log2 = power;
  if (!fs.existsSync(ptau)) {
    let t = Date.now();
    sh(`npx snarkjs powersoftau new bn128 ${power} pot${power}_0.ptau`);
    sh(`npx snarkjs powersoftau contribute pot${power}_0.ptau pot${power}_1.ptau --name=bench -e="benchmark entropy"`);
    sh(`npx snarkjs powersoftau prepare phase2 pot${power}_1.ptau ${ptau}`);
    fs.unlinkSync(`pot${power}_0.ptau`); fs.unlinkSync(`pot${power}_1.ptau`);
    res.ptau_s = (Date.now() - t) / 1000;
  }
  let t = Date.now();
  await snarkjs.zKey.newZKey(`${name}.r1cs`, ptau, `${name}.zkey`);
  res.setup_s = (Date.now() - t) / 1000;
  const vk = await snarkjs.zKey.exportVerificationKey(`${name}.zkey`);
  const input = JSON.parse(fs.readFileSync(`tmp/${name}/input.json`));
  const wt = [], pt = [], vt = [];
  let proof, pub;
  for (let i = 0; i < 3; i++) {
    t = Date.now();
    await snarkjs.wtns.calculate(input, `${name}_js/${name}.wasm`, `${name}.wtns`);
    wt.push((Date.now() - t) / 1000);
    t = Date.now();
    ({ proof, publicSignals: pub } = await snarkjs.groth16.prove(`${name}.zkey`, `${name}.wtns`));
    pt.push((Date.now() - t) / 1000);
  }
  for (let i = 0; i < 10; i++) {
    t = performance.now();
    const ok = await snarkjs.groth16.verify(vk, pub, proof);
    vt.push(performance.now() - t);
    if (!ok) throw new Error("verification failed");
  }
  const med = (a) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];
  res.witness_s = med(wt); res.prove_s = med(pt); res.verify_ms = med(vt);
  res.proof_json_bytes = JSON.stringify(proof).length;
  res.proof_bytes = 2 * 32 + 4 * 32 + 2 * 32; // A (G1), B (G2), C (G1), uncompressed affine
  res.public_inputs = pub.length;
  res.zkey_mb = fs.statSync(`${name}.zkey`).size / 1e6;
  res.rss_mb = process.memoryUsage().rss / 1e6;
  if (kind === "harp" && args[0] === "20" && args[1] === "64") {
    fs.writeFileSync("verifier_harp.sol", await snarkjs.zKey.exportSolidityVerifier(`${name}.zkey`,
      { groth16: fs.readFileSync("node_modules/snarkjs/templates/verifier_groth16.sol.ejs", "utf8") }));
    fs.writeFileSync("calldata_harp.txt", await snarkjs.groth16.exportSolidityCallData(proof, pub));
  }
  fs.rmSync(`${name}.zkey`, { force: true }); fs.rmSync(`${name}.wtns`, { force: true });
}
fs.rmSync(`${name}.circom`, { force: true }); fs.rmSync(`${name}.r1cs`, { force: true });
fs.rmSync(`${name}_js`, { recursive: true, force: true });
fs.appendFileSync("zk_results.jsonl", JSON.stringify(res) + "\n");
console.log(JSON.stringify(res));
process.exit(0);
