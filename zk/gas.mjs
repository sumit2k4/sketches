// Deploys the snarkjs Groth16 verifier on a local in-process EVM and measures gas.
import fs from "fs";
import solc from "solc";
import ganache from "ganache";
import { ethers } from "ethers";
const src = fs.readFileSync("verifier_harp.sol", "utf8");
const input = { language: "Solidity", sources: { "v.sol": { content: src } }, settings: { optimizer: { enabled: true, runs: 200 }, outputSelection: { "*": { "*": ["abi", "evm.bytecode.object"] } } } };
const out = JSON.parse(solc.compile(JSON.stringify(input)));
if (out.errors && out.errors.some((e) => e.severity === "error")) { console.log(out.errors); process.exit(1); }
const c = out.contracts["v.sol"][Object.keys(out.contracts["v.sol"])[0]];
const provider = new ethers.BrowserProvider(ganache.provider({ logging: { quiet: true }, chain: { hardfork: "shanghai" } }));
const signer = await provider.getSigner(0);
const factory = new ethers.ContractFactory(c.abi, "0x" + c.evm.bytecode.object, signer);
const ctr = await factory.deploy();
const dr = await ctr.deploymentTransaction().wait();
const cd = JSON.parse("[" + fs.readFileSync("calldata_harp.txt", "utf8") + "]");
const ok = await ctr.verifyProof.staticCall(...cd);
const tx = await signer.sendTransaction({ to: await ctr.getAddress(), data: ctr.interface.encodeFunctionData("verifyProof", cd) });
const rc = await tx.wait();
const bad = JSON.parse(JSON.stringify(cd)); bad[3][0] = "0x" + (BigInt(bad[3][0]) + 1n).toString(16).padStart(64, "0");
const okBad = await ctr.verifyProof.staticCall(...bad);
const res = { deploy_gas: Number(dr.gasUsed), verify_gas: Number(rc.gasUsed), valid_accepts: ok, tampered_accepts: okBad, bytecode_bytes: c.evm.bytecode.object.length / 2, calldata_bytes: (tx.data.length - 2) / 2 };
fs.writeFileSync("gas_result.json", JSON.stringify(res));
console.log(JSON.stringify(res));
process.exit(0);
