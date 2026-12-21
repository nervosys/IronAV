//! VP9 inverse transforms (DCT, ADST, Walsh-Hadamard), translated from FFmpeg's vp9dsp_template.c.

#[inline]
fn r14(x: i64) -> i64 {
    (x + (1 << 13)) >> 14
}

fn idct4(v: &[i64], out: &mut [i64]) {
    let t0 = r14((v[0] + v[2]) * 11585);
    let t1 = r14((v[0] - v[2]) * 11585);
    let t2 = r14(v[1] * 6270 - v[3] * 15137);
    let t3 = r14(v[1] * 15137 + v[3] * 6270);

    out[0] = t0 + t3;
    out[1] = t1 + t2;
    out[2] = t1 - t2;
    out[3] = t0 - t3;
}

fn iadst4(v: &[i64], out: &mut [i64]) {
    let t0 = 5283 * v[0] + 15212 * v[2] + 9929 * v[3];
    let t1 = 9929 * v[0] - 5283 * v[2] - 15212 * v[3];
    let t2 = 13377 * (v[0] - v[2] + v[3]);
    let t3 = 13377 * v[1];

    out[0] = r14(t0 + t3);
    out[1] = r14(t1 + t3);
    out[2] = r14(t2);
    out[3] = r14(t0 + t1 - t3);
}

fn idct8(v: &[i64], out: &mut [i64]) {
    let t0a = r14((v[0] + v[4]) * 11585);
    let t1a = r14((v[0] - v[4]) * 11585);
    let t2a = r14(v[2] * 6270 - v[6] * 15137);
    let t3a = r14(v[2] * 15137 + v[6] * 6270);
    let t4a = r14(v[1] * 3196 - v[7] * 16069);
    let t5a = r14(v[5] * 13623 - v[3] * 9102);
    let t6a = r14(v[5] * 9102 + v[3] * 13623);
    let t7a = r14(v[1] * 16069 + v[7] * 3196);

    let t0 = t0a + t3a;
    let t1 = t1a + t2a;
    let t2 = t1a - t2a;
    let t3 = t0a - t3a;
    let t4 = t4a + t5a;
    let t5a = t4a - t5a;
    let t7 = t7a + t6a;
    let t6a = t7a - t6a;

    let t5 = r14((t6a - t5a) * 11585);
    let t6 = r14((t6a + t5a) * 11585);

    out[0] = t0 + t7;
    out[1] = t1 + t6;
    out[2] = t2 + t5;
    out[3] = t3 + t4;
    out[4] = t3 - t4;
    out[5] = t2 - t5;
    out[6] = t1 - t6;
    out[7] = t0 - t7;
}

fn iadst8(v: &[i64], out: &mut [i64]) {
    let t0a = 16305 * v[7] + 1606 * v[0];
    let t1a = 1606 * v[7] - 16305 * v[0];
    let t2a = 14449 * v[5] + 7723 * v[2];
    let t3a = 7723 * v[5] - 14449 * v[2];
    let t4a = 10394 * v[3] + 12665 * v[4];
    let t5a = 12665 * v[3] - 10394 * v[4];
    let t6a = 4756 * v[1] + 15679 * v[6];
    let t7a = 15679 * v[1] - 4756 * v[6];

    let t0 = r14(t0a + t4a);
    let t1 = r14(t1a + t5a);
    let t2 = r14(t2a + t6a);
    let t3 = r14(t3a + t7a);
    let t4 = r14(t0a - t4a);
    let t5 = r14(t1a - t5a);
    let t6 = r14(t2a - t6a);
    let t7 = r14(t3a - t7a);

    let t4a = 15137 * t4 + 6270 * t5;
    let t5a = 6270 * t4 - 15137 * t5;
    let t6a = 15137 * t7 - 6270 * t6;
    let t7a = 6270 * t7 + 15137 * t6;

    out[0] = t0 + t2;
    out[7] = -(t1 + t3);
    let t2 = t0 - t2;
    let t3 = t1 - t3;

    out[1] = -r14(t4a + t6a);
    out[6] = r14(t5a + t7a);
    let t6 = r14(t4a - t6a);
    let t7 = r14(t5a - t7a);

    out[3] = -r14((t2 + t3) * 11585);
    out[4] = r14((t2 - t3) * 11585);
    out[2] = r14((t6 + t7) * 11585);
    out[5] = -r14((t6 - t7) * 11585);
}

fn idct16(v: &[i64], out: &mut [i64]) {
    let mut t0a = r14((v[0] + v[8]) * 11585);
    let mut t1a = r14((v[0] - v[8]) * 11585);
    let mut t2a = r14(v[4] * 6270 - v[12] * 15137);
    let mut t3a = r14(v[4] * 15137 + v[12] * 6270);
    let t4a = r14(v[2] * 3196 - v[14] * 16069);
    let t7a = r14(v[2] * 16069 + v[14] * 3196);
    let mut t5a = r14(v[10] * 13623 - v[6] * 9102);
    let mut t6a = r14(v[10] * 9102 + v[6] * 13623);
    let mut t8a = r14(v[1] * 1606 - v[15] * 16305);
    let mut t15a = r14(v[1] * 16305 + v[15] * 1606);
    let mut t9a = r14(v[9] * 12665 - v[7] * 10394);
    let mut t14a = r14(v[9] * 10394 + v[7] * 12665);
    let mut t10a = r14(v[5] * 7723 - v[11] * 14449);
    let mut t13a = r14(v[5] * 14449 + v[11] * 7723);
    let mut t11a = r14(v[13] * 15679 - v[3] * 4756);
    let mut t12a = r14(v[13] * 4756 + v[3] * 15679);

    let t0 = t0a + t3a;
    let t1 = t1a + t2a;
    let t2 = t1a - t2a;
    let t3 = t0a - t3a;
    let mut t4 = t4a + t5a;
    let mut t5 = t4a - t5a;
    let mut t6 = t7a - t6a;
    let mut t7 = t7a + t6a;
    let t8 = t8a + t9a;
    let mut t9 = t8a - t9a;
    let mut t10 = t11a - t10a;
    let mut t11 = t11a + t10a;
    let mut t12 = t12a + t13a;
    let mut t13 = t12a - t13a;
    let mut t14 = t15a - t14a;
    let t15 = t15a + t14a;

    t5a = r14((t6 - t5) * 11585);
    t6a = r14((t6 + t5) * 11585);
    t9a = r14(t14 * 6270 - t9 * 15137);
    t14a = r14(t14 * 15137 + t9 * 6270);
    t10a = r14(-(t13 * 15137 + t10 * 6270));
    t13a = r14(t13 * 6270 - t10 * 15137);

    t0a = t0 + t7;
    t1a = t1 + t6a;
    t2a = t2 + t5a;
    t3a = t3 + t4;
    t4 = t3 - t4;
    t5 = t2 - t5a;
    t6 = t1 - t6a;
    t7 = t0 - t7;
    t8a = t8 + t11;
    t9 = t9a + t10a;
    t10 = t9a - t10a;
    t11a = t8 - t11;
    t12a = t15 - t12;
    t13 = t14a - t13a;
    t14 = t14a + t13a;
    t15a = t15 + t12;

    t10a = r14((t13 - t10) * 11585);
    t13a = r14((t13 + t10) * 11585);
    t11 = r14((t12a - t11a) * 11585);
    t12 = r14((t12a + t11a) * 11585);

    out[0] = t0a + t15a;
    out[1] = t1a + t14;
    out[2] = t2a + t13a;
    out[3] = t3a + t12;
    out[4] = t4 + t11;
    out[5] = t5 + t10a;
    out[6] = t6 + t9;
    out[7] = t7 + t8a;
    out[8] = t7 - t8a;
    out[9] = t6 - t9;
    out[10] = t5 - t10a;
    out[11] = t4 - t11;
    out[12] = t3a - t12;
    out[13] = t2a - t13a;
    out[14] = t1a - t14;
    out[15] = t0a - t15a;
}

fn iadst16(v: &[i64], out: &mut [i64]) {
    let mut t0 = v[15] * 16364 + v[0] * 804;
    let mut t1 = v[15] * 804 - v[0] * 16364;
    let mut t2 = v[13] * 15893 + v[2] * 3981;
    let mut t3 = v[13] * 3981 - v[2] * 15893;
    let mut t4 = v[11] * 14811 + v[4] * 7005;
    let mut t5 = v[11] * 7005 - v[4] * 14811;
    let mut t6 = v[9] * 13160 + v[6] * 9760;
    let mut t7 = v[9] * 9760 - v[6] * 13160;
    let mut t8 = v[7] * 11003 + v[8] * 12140;
    let mut t9 = v[7] * 12140 - v[8] * 11003;
    let mut t10 = v[5] * 8423 + v[10] * 14053;
    let mut t11 = v[5] * 14053 - v[10] * 8423;
    let mut t12 = v[3] * 5520 + v[12] * 15426;
    let mut t13 = v[3] * 15426 - v[12] * 5520;
    let mut t14 = v[1] * 2404 + v[14] * 16207;
    let mut t15 = v[1] * 16207 - v[14] * 2404;

    let t0a = r14(t0 + t8);
    let t1a = r14(t1 + t9);
    let t2a = r14(t2 + t10);
    let t3a = r14(t3 + t11);
    let mut t4a = r14(t4 + t12);
    let mut t5a = r14(t5 + t13);
    let mut t6a = r14(t6 + t14);
    let mut t7a = r14(t7 + t15);
    let mut t8a = r14(t0 - t8);
    let mut t9a = r14(t1 - t9);
    let mut t10a = r14(t2 - t10);
    let mut t11a = r14(t3 - t11);
    let mut t12a = r14(t4 - t12);
    let mut t13a = r14(t5 - t13);
    let mut t14a = r14(t6 - t14);
    let mut t15a = r14(t7 - t15);

    t8 = t8a * 16069 + t9a * 3196;
    t9 = t8a * 3196 - t9a * 16069;
    t10 = t10a * 9102 + t11a * 13623;
    t11 = t10a * 13623 - t11a * 9102;
    t12 = t13a * 16069 - t12a * 3196;
    t13 = t13a * 3196 + t12a * 16069;
    t14 = t15a * 9102 - t14a * 13623;
    t15 = t15a * 13623 + t14a * 9102;

    t0 = t0a + t4a;
    t1 = t1a + t5a;
    t2 = t2a + t6a;
    t3 = t3a + t7a;
    t4 = t0a - t4a;
    t5 = t1a - t5a;
    t6 = t2a - t6a;
    t7 = t3a - t7a;
    t8a = r14(t8 + t12);
    t9a = r14(t9 + t13);
    t10a = r14(t10 + t14);
    t11a = r14(t11 + t15);
    t12a = r14(t8 - t12);
    t13a = r14(t9 - t13);
    t14a = r14(t10 - t14);
    t15a = r14(t11 - t15);

    t4a = t4 * 15137 + t5 * 6270;
    t5a = t4 * 6270 - t5 * 15137;
    t6a = t7 * 15137 - t6 * 6270;
    t7a = t7 * 6270 + t6 * 15137;
    t12 = t12a * 15137 + t13a * 6270;
    t13 = t12a * 6270 - t13a * 15137;
    t14 = t15a * 15137 - t14a * 6270;
    t15 = t15a * 6270 + t14a * 15137;

    out[0] = t0 + t2;
    out[15] = -(t1 + t3);
    let t2a = t0 - t2;
    let t3a = t1 - t3;
    out[3] = -r14(t4a + t6a);
    out[12] = r14(t5a + t7a);
    t6 = r14(t4a - t6a);
    t7 = r14(t5a - t7a);
    out[1] = -(t8a + t10a);
    out[14] = t9a + t11a;
    t10 = t8a - t10a;
    t11 = t9a - t11a;
    out[2] = r14(t12 + t14);
    out[13] = -r14(t13 + t15);
    let t14a = r14(t12 - t14);
    let t15a = r14(t13 - t15);

    out[7] = r14(-(t2a + t3a) * 11585);
    out[8] = r14((t2a - t3a) * 11585);
    out[4] = r14((t7 + t6) * 11585);
    out[11] = r14((t7 - t6) * 11585);
    out[6] = r14((t11 + t10) * 11585);
    out[9] = r14((t11 - t10) * 11585);
    out[5] = r14(-(t14a + t15a) * 11585);
    out[10] = r14((t14a - t15a) * 11585);
}

fn idct32(v: &[i64], out: &mut [i64]) {
    let mut t0a = r14((v[0] + v[16]) * 11585);
    let mut t1a = r14((v[0] - v[16]) * 11585);
    let mut t2a = r14(v[8] * 6270 - v[24] * 15137);
    let mut t3a = r14(v[8] * 15137 + v[24] * 6270);
    let mut t4a = r14(v[4] * 3196 - v[28] * 16069);
    let mut t7a = r14(v[4] * 16069 + v[28] * 3196);
    let mut t5a = r14(v[20] * 13623 - v[12] * 9102);
    let mut t6a = r14(v[20] * 9102 + v[12] * 13623);
    let mut t8a = r14(v[2] * 1606 - v[30] * 16305);
    let mut t15a = r14(v[2] * 16305 + v[30] * 1606);
    let mut t9a = r14(v[18] * 12665 - v[14] * 10394);
    let mut t14a = r14(v[18] * 10394 + v[14] * 12665);
    let mut t10a = r14(v[10] * 7723 - v[22] * 14449);
    let mut t13a = r14(v[10] * 14449 + v[22] * 7723);
    let mut t11a = r14(v[26] * 15679 - v[6] * 4756);
    let mut t12a = r14(v[26] * 4756 + v[6] * 15679);
    let mut t16a = r14(v[1] * 804 - v[31] * 16364);
    let mut t31a = r14(v[1] * 16364 + v[31] * 804);
    let mut t17a = r14(v[17] * 12140 - v[15] * 11003);
    let mut t30a = r14(v[17] * 11003 + v[15] * 12140);
    let mut t18a = r14(v[9] * 7005 - v[23] * 14811);
    let mut t29a = r14(v[9] * 14811 + v[23] * 7005);
    let mut t19a = r14(v[25] * 15426 - v[7] * 5520);
    let mut t28a = r14(v[25] * 5520 + v[7] * 15426);
    let mut t20a = r14(v[5] * 3981 - v[27] * 15893);
    let mut t27a = r14(v[5] * 15893 + v[27] * 3981);
    let mut t21a = r14(v[21] * 14053 - v[11] * 8423);
    let mut t26a = r14(v[21] * 8423 + v[11] * 14053);
    let mut t22a = r14(v[13] * 9760 - v[19] * 13160);
    let mut t25a = r14(v[13] * 13160 + v[19] * 9760);
    let mut t23a = r14(v[29] * 16207 - v[3] * 2404);
    let mut t24a = r14(v[29] * 2404 + v[3] * 16207);

    let mut t0 = t0a + t3a;
    let mut t1 = t1a + t2a;
    let mut t2 = t1a - t2a;
    let mut t3 = t0a - t3a;
    let mut t4 = t4a + t5a;
    let mut t5 = t4a - t5a;
    let mut t6 = t7a - t6a;
    let mut t7 = t7a + t6a;
    let mut t8 = t8a + t9a;
    let mut t9 = t8a - t9a;
    let mut t10 = t11a - t10a;
    let mut t11 = t11a + t10a;
    let mut t12 = t12a + t13a;
    let mut t13 = t12a - t13a;
    let mut t14 = t15a - t14a;
    let mut t15 = t15a + t14a;
    let mut t16 = t16a + t17a;
    let mut t17 = t16a - t17a;
    let mut t18 = t19a - t18a;
    let mut t19 = t19a + t18a;
    let mut t20 = t20a + t21a;
    let mut t21 = t20a - t21a;
    let mut t22 = t23a - t22a;
    let mut t23 = t23a + t22a;
    let mut t24 = t24a + t25a;
    let mut t25 = t24a - t25a;
    let mut t26 = t27a - t26a;
    let mut t27 = t27a + t26a;
    let mut t28 = t28a + t29a;
    let mut t29 = t28a - t29a;
    let mut t30 = t31a - t30a;
    let mut t31 = t31a + t30a;

    t5a = r14((t6 - t5) * 11585);
    t6a = r14((t6 + t5) * 11585);
    t9a = r14(t14 * 6270 - t9 * 15137);
    t14a = r14(t14 * 15137 + t9 * 6270);
    t10a = r14(-(t13 * 15137 + t10 * 6270));
    t13a = r14(t13 * 6270 - t10 * 15137);
    t17a = r14(t30 * 3196 - t17 * 16069);
    t30a = r14(t30 * 16069 + t17 * 3196);
    t18a = r14(-(t29 * 16069 + t18 * 3196));
    t29a = r14(t29 * 3196 - t18 * 16069);
    t21a = r14(t26 * 13623 - t21 * 9102);
    t26a = r14(t26 * 9102 + t21 * 13623);
    t22a = r14(-(t25 * 9102 + t22 * 13623));
    t25a = r14(t25 * 13623 - t22 * 9102);

    t0a = t0 + t7;
    t1a = t1 + t6a;
    t2a = t2 + t5a;
    t3a = t3 + t4;
    t4a = t3 - t4;
    t5 = t2 - t5a;
    t6 = t1 - t6a;
    t7a = t0 - t7;
    t8a = t8 + t11;
    t9 = t9a + t10a;
    t10 = t9a - t10a;
    t11a = t8 - t11;
    t12a = t15 - t12;
    t13 = t14a - t13a;
    t14 = t14a + t13a;
    t15a = t15 + t12;
    t16a = t16 + t19;
    t17 = t17a + t18a;
    t18 = t17a - t18a;
    t19a = t16 - t19;
    t20a = t23 - t20;
    t21 = t22a - t21a;
    t22 = t22a + t21a;
    t23a = t23 + t20;
    t24a = t24 + t27;
    t25 = t25a + t26a;
    t26 = t25a - t26a;
    t27a = t24 - t27;
    t28a = t31 - t28;
    t29 = t30a - t29a;
    t30 = t30a + t29a;
    t31a = t31 + t28;

    t10a = r14((t13 - t10) * 11585);
    t13a = r14((t13 + t10) * 11585);
    t11 = r14((t12a - t11a) * 11585);
    t12 = r14((t12a + t11a) * 11585);
    t18a = r14(t29 * 6270 - t18 * 15137);
    t29a = r14(t29 * 15137 + t18 * 6270);
    t19 = r14(t28a * 6270 - t19a * 15137);
    t28 = r14(t28a * 15137 + t19a * 6270);
    t20 = r14(-(t27a * 15137 + t20a * 6270));
    t27 = r14(t27a * 6270 - t20a * 15137);
    t21a = r14(-(t26 * 15137 + t21 * 6270));
    t26a = r14(t26 * 6270 - t21 * 15137);

    t0 = t0a + t15a;
    t1 = t1a + t14;
    t2 = t2a + t13a;
    t3 = t3a + t12;
    t4 = t4a + t11;
    t5a = t5 + t10a;
    t6a = t6 + t9;
    t7 = t7a + t8a;
    t8 = t7a - t8a;
    t9a = t6 - t9;
    t10 = t5 - t10a;
    t11a = t4a - t11;
    t12a = t3a - t12;
    t13 = t2a - t13a;
    t14a = t1a - t14;
    t15 = t0a - t15a;
    t16 = t16a + t23a;
    t17a = t17 + t22;
    t18 = t18a + t21a;
    t19a = t19 + t20;
    t20a = t19 - t20;
    t21 = t18a - t21a;
    t22a = t17 - t22;
    t23 = t16a - t23a;
    t24 = t31a - t24a;
    t25a = t30 - t25;
    t26 = t29a - t26a;
    t27a = t28 - t27;
    t28a = t28 + t27;
    t29 = t29a + t26a;
    t30a = t30 + t25;
    t31 = t31a + t24a;

    t20 = r14((t27a - t20a) * 11585);
    t27 = r14((t27a + t20a) * 11585);
    t21a = r14((t26 - t21) * 11585);
    t26a = r14((t26 + t21) * 11585);
    t22 = r14((t25a - t22a) * 11585);
    t25 = r14((t25a + t22a) * 11585);
    t23a = r14((t24 - t23) * 11585);
    t24a = r14((t24 + t23) * 11585);

    out[0] = t0 + t31;
    out[1] = t1 + t30a;
    out[2] = t2 + t29;
    out[3] = t3 + t28a;
    out[4] = t4 + t27;
    out[5] = t5a + t26a;
    out[6] = t6a + t25;
    out[7] = t7 + t24a;
    out[8] = t8 + t23a;
    out[9] = t9a + t22;
    out[10] = t10 + t21a;
    out[11] = t11a + t20;
    out[12] = t12a + t19a;
    out[13] = t13 + t18;
    out[14] = t14a + t17a;
    out[15] = t15 + t16;
    out[16] = t15 - t16;
    out[17] = t14a - t17a;
    out[18] = t13 - t18;
    out[19] = t12a - t19a;
    out[20] = t11a - t20;
    out[21] = t10 - t21a;
    out[22] = t9a - t22;
    out[23] = t8 - t23a;
    out[24] = t7 - t24a;
    out[25] = t6a - t25;
    out[26] = t5a - t26a;
    out[27] = t4 - t27;
    out[28] = t3 - t28a;
    out[29] = t2 - t29;
    out[30] = t1 - t30a;
    out[31] = t0 - t31;
}

fn tx_1d(adst: bool, n: usize, v: &[i64], out: &mut [i64]) {
    match (n, adst) {
        (4, false) => idct4(v, out),
        (4, true) => iadst4(v, out),
        (8, false) => idct8(v, out),
        (8, true) => iadst8(v, out),
        (16, false) => idct16(v, out),
        (16, true) => iadst16(v, out),
        _ => idct32(v, out),
    }
}

/// Adds constant `v` to an `n x n` block in `dst`, clamping to `[0, max]`.
#[inline]
fn add_dc_block(dst: &mut [u16], stride: usize, n: usize, v: i64, max: i64, has_avx2: bool) {
    if v == 0 {
        return;
    }
    let vc = v.clamp(-max, max) as i16;
    let max16 = max as i16;
    #[cfg(target_arch = "x86_64")]
    {
        if n >= 16 && has_avx2 {
            // SAFETY: AVX2 checked above, `dst` has at least `(n-1)*stride + n` samples.
            unsafe { add_dc_block_avx2(dst, stride, n, vc, max16) };
            return;
        }
        // SAFETY: SSE2 is baseline on x86_64; `n` is 4, 8, 16, or 32.
        unsafe { add_dc_block_sse2(dst, stride, n, vc, max16) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = has_avx2;
        for j in 0..n {
            let row = &mut dst[j * stride..j * stride + n];
            for p in row {
                *p = (*p as i32 + vc as i32).clamp(0, max16 as i32) as u16;
            }
        }
    }
}

/// Adds constant `v` to an `n x n` 8-bit block in `dst`, saturating to `[0, 255]`.
#[inline]
fn add_dc_block_u8(dst: &mut [u8], stride: usize, n: usize, v: i64, has_avx2: bool) {
    if v == 0 {
        return;
    }
    let vc = v.clamp(-255, 255) as i32;
    #[cfg(target_arch = "x86_64")]
    {
        if n == 32 && has_avx2 {
            // SAFETY: AVX2 checked above; `dst` has at least `31*stride + 32` bytes.
            unsafe { add_dc_block_u8_avx2_32(dst, stride, vc) };
            return;
        }
        // SAFETY: SSE2 is baseline on x86_64; `n` is 4, 8, 16, or 32.
        unsafe { add_dc_block_u8_sse2(dst, stride, n, vc) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = has_avx2;
        if vc > 0 {
            let d = vc as u8;
            for j in 0..n {
                for p in &mut dst[j * stride..j * stride + n] {
                    *p = p.saturating_add(d);
                }
            }
        } else {
            let d = (-vc) as u8;
            for j in 0..n {
                for p in &mut dst[j * stride..j * stride + n] {
                    *p = p.saturating_sub(d);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
unsafe fn add_dc_block_u8_sse2(dst: &mut [u8], stride: usize, n: usize, vc: i32) {
    use std::arch::x86_64::*;
    let base = dst.as_mut_ptr();
    let pos = vc > 0;
    let vd = _mm_set1_epi8((if pos { vc } else { -vc }) as u8 as i8);
    if n == 4 {
        for j in 0..4 {
            let p = base.add(j * stride);
            let s = _mm_cvtsi32_si128((p as *const i32).read_unaligned());
            let r = if pos { _mm_adds_epu8(s, vd) } else { _mm_subs_epu8(s, vd) };
            (p as *mut i32).write_unaligned(_mm_cvtsi128_si32(r));
        }
    } else if n == 8 {
        for j in 0..8 {
            let p = base.add(j * stride);
            let s = _mm_loadl_epi64(p.cast());
            let r = if pos { _mm_adds_epu8(s, vd) } else { _mm_subs_epu8(s, vd) };
            _mm_storel_epi64(p.cast(), r);
        }
    } else {
        for j in 0..n {
            let row = base.add(j * stride);
            let mut x = 0usize;
            while x < n {
                let p = row.add(x);
                let s = _mm_loadu_si128(p.cast());
                let r = if pos { _mm_adds_epu8(s, vd) } else { _mm_subs_epu8(s, vd) };
                _mm_storeu_si128(p.cast(), r);
                x += 16;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_dc_block_u8_avx2_32(dst: &mut [u8], stride: usize, vc: i32) {
    use std::arch::x86_64::*;
    let base = dst.as_mut_ptr();
    let pos = vc > 0;
    let vd = _mm256_set1_epi8((if pos { vc } else { -vc }) as u8 as i8);
    if pos {
        for j in 0..32 {
            let p = base.add(j * stride);
            let s = _mm256_loadu_si256(p.cast());
            _mm256_storeu_si256(p.cast(), _mm256_adds_epu8(s, vd));
        }
    } else {
        for j in 0..32 {
            let p = base.add(j * stride);
            let s = _mm256_loadu_si256(p.cast());
            _mm256_storeu_si256(p.cast(), _mm256_subs_epu8(s, vd));
        }
    }
}

trait ItxSample: Copy {
    const IS_U8: bool;
    fn to_i64(self) -> i64;
    fn from_i64(v: i64) -> Self;
}

impl ItxSample for u16 {
    const IS_U8: bool = false;
    #[inline(always)]
    fn to_i64(self) -> i64 {
        self as i64
    }
    #[inline(always)]
    fn from_i64(v: i64) -> Self {
        v as u16
    }
}

impl ItxSample for u8 {
    const IS_U8: bool = true;
    #[inline(always)]
    fn to_i64(self) -> i64 {
        self as i64
    }
    #[inline(always)]
    fn from_i64(v: i64) -> Self {
        v as u8
    }
}

#[cfg(target_arch = "x86_64")]
unsafe fn add_dc_block_sse2(dst: &mut [u16], stride: usize, n: usize, vc: i16, max16: i16) {
    use std::arch::x86_64::*;
    let vd = _mm_set1_epi16(vc);
    let zero = _mm_setzero_si128();
    let vmax = _mm_set1_epi16(max16);
    let base = dst.as_mut_ptr();
    if n == 4 {
        for j in 0..4 {
            let p = base.add(j * stride);
            let s = _mm_loadl_epi64(p.cast());
            let r = _mm_min_epi16(_mm_max_epi16(_mm_add_epi16(s, vd), zero), vmax);
            _mm_storel_epi64(p.cast(), r);
        }
    } else {
        for j in 0..n {
            let row = base.add(j * stride);
            let mut x = 0usize;
            while x < n {
                let p = row.add(x);
                let s = _mm_loadu_si128(p.cast());
                let r = _mm_min_epi16(_mm_max_epi16(_mm_add_epi16(s, vd), zero), vmax);
                _mm_storeu_si128(p.cast(), r);
                x += 8;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_dc_block_avx2(dst: &mut [u16], stride: usize, n: usize, vc: i16, max16: i16) {
    use std::arch::x86_64::*;
    let vd = _mm256_set1_epi16(vc);
    let zero = _mm256_setzero_si256();
    let vmax = _mm256_set1_epi16(max16);
    let base = dst.as_mut_ptr();
    for j in 0..n {
        let row = base.add(j * stride);
        let mut x = 0usize;
        while x < n {
            let p = row.add(x);
            let s = _mm256_loadu_si256(p.cast());
            let r = _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(s, vd), zero), vmax);
            _mm256_storeu_si256(p.cast(), r);
            x += 16;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn idct4x4_add_avx2<T: ItxSample>(coefs: &mut [i32], dst: &mut [T], stride: usize, max: i32, first_adst: bool, second_adst: bool) -> bool {
    use std::arch::x86_64::*;
    let cp = coefs.as_mut_ptr();
    let r0 = _mm_loadu_si128(cp.cast());
    let r1 = _mm_loadu_si128(cp.add(4).cast());
    let r2 = _mm_loadu_si128(cp.add(8).cast());
    let r3 = _mm_loadu_si128(cp.add(12).cast());

    let lim = if first_adst || second_adst { 10000 } else { 24000 };
    let amax = _mm_max_epi32(
        _mm_max_epi32(_mm_abs_epi32(r0), _mm_abs_epi32(r1)),
        _mm_max_epi32(_mm_abs_epi32(r2), _mm_abs_epi32(r3)),
    );
    if _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpgt_epi32(amax, _mm_set1_epi32(lim)))) != 0 {
        return false;
    }

    let c11585 = _mm_set1_epi32(11585);
    let c6270 = _mm_set1_epi32(6270);
    let c15137 = _mm_set1_epi32(15137);
    let c5283 = _mm_set1_epi32(5283);
    let c15212 = _mm_set1_epi32(15212);
    let c9929 = _mm_set1_epi32(9929);
    let c13377 = _mm_set1_epi32(13377);
    let rnd14 = _mm_set1_epi32(1 << 13);

    macro_rules! idct4_1d {
        ($v0:expr, $v1:expr, $v2:expr, $v3:expr) => {{
            let t0 = _mm_srai_epi32(_mm_add_epi32(_mm_mullo_epi32(_mm_add_epi32($v0, $v2), c11585), rnd14), 14);
            let t1 = _mm_srai_epi32(_mm_add_epi32(_mm_mullo_epi32(_mm_sub_epi32($v0, $v2), c11585), rnd14), 14);
            let t2 = _mm_srai_epi32(
                _mm_add_epi32(_mm_sub_epi32(_mm_mullo_epi32($v1, c6270), _mm_mullo_epi32($v3, c15137)), rnd14),
                14,
            );
            let t3 = _mm_srai_epi32(
                _mm_add_epi32(_mm_add_epi32(_mm_mullo_epi32($v1, c15137), _mm_mullo_epi32($v3, c6270)), rnd14),
                14,
            );
            (
                _mm_add_epi32(t0, t3),
                _mm_add_epi32(t1, t2),
                _mm_sub_epi32(t1, t2),
                _mm_sub_epi32(t0, t3),
            )
        }};
    }
    macro_rules! iadst4_1d {
        ($v0:expr, $v1:expr, $v2:expr, $v3:expr) => {{
            let t0 = _mm_add_epi32(
                _mm_add_epi32(_mm_mullo_epi32($v0, c5283), _mm_mullo_epi32($v2, c15212)),
                _mm_mullo_epi32($v3, c9929),
            );
            let t1 = _mm_sub_epi32(
                _mm_sub_epi32(_mm_mullo_epi32($v0, c9929), _mm_mullo_epi32($v2, c5283)),
                _mm_mullo_epi32($v3, c15212),
            );
            let t2 = _mm_mullo_epi32(_mm_add_epi32(_mm_sub_epi32($v0, $v2), $v3), c13377);
            let t3 = _mm_mullo_epi32($v1, c13377);
            (
                _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(t0, t3), rnd14), 14),
                _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(t1, t3), rnd14), 14),
                _mm_srai_epi32(_mm_add_epi32(t2, rnd14), 14),
                _mm_srai_epi32(_mm_add_epi32(_mm_sub_epi32(_mm_add_epi32(t0, t1), t3), rnd14), 14),
            )
        }};
    }

    let (o0, o1, o2, o3) = if first_adst { iadst4_1d!(r0, r1, r2, r3) } else { idct4_1d!(r0, r1, r2, r3) };
    let zero = _mm_setzero_si128();
    _mm_storeu_si128(cp.cast(), zero);
    _mm_storeu_si128(cp.add(4).cast(), zero);
    _mm_storeu_si128(cp.add(8).cast(), zero);
    _mm_storeu_si128(cp.add(12).cast(), zero);

    // 4x4 i32 transpose: t_x[i] = o_i[x]
    let u0 = _mm_unpacklo_epi32(o0, o1);
    let u1 = _mm_unpackhi_epi32(o0, o1);
    let u2 = _mm_unpacklo_epi32(o2, o3);
    let u3 = _mm_unpackhi_epi32(o2, o3);
    let t0 = _mm_unpacklo_epi64(u0, u2);
    let t1 = _mm_unpackhi_epi64(u0, u2);
    let t2 = _mm_unpacklo_epi64(u1, u3);
    let t3 = _mm_unpackhi_epi64(u1, u3);

    let (y0, y1, y2, y3) = if second_adst { iadst4_1d!(t0, t1, t2, t3) } else { idct4_1d!(t0, t1, t2, t3) };
    let rnd4 = _mm_set1_epi32(8);
    let vmax = _mm_set1_epi32(max);
    let base = dst.as_mut_ptr();
    if T::IS_U8 {
        let base8 = base.cast::<u8>();
        for (j, y) in [y0, y1, y2, y3].into_iter().enumerate() {
            let p = base8.add(j * stride);
            let res = _mm_srai_epi32(_mm_add_epi32(y, rnd4), 4);
            let cur = _mm_cvtepu8_epi32(_mm_cvtsi32_si128((p as *const i32).read_unaligned()));
            let sum = _mm_add_epi32(cur, res);
            let p16 = _mm_packs_epi32(sum, sum);
            let p8 = _mm_packus_epi16(p16, p16);
            (p as *mut i32).write_unaligned(_mm_cvtsi128_si32(p8));
        }
    } else {
        let base16 = base.cast::<u16>();
        for (j, y) in [y0, y1, y2, y3].into_iter().enumerate() {
            let p = base16.add(j * stride);
            let res = _mm_srai_epi32(_mm_add_epi32(y, rnd4), 4);
            let cur = _mm_cvtepu16_epi32(_mm_loadl_epi64(p.cast()));
            let sum = _mm_min_epi32(_mm_max_epi32(_mm_add_epi32(cur, res), zero), vmax);
            _mm_storel_epi64(p.cast(), _mm_packus_epi32(sum, sum));
        }
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn iadst8_1d_avx2(v: &[std::arch::x86_64::__m256i; 8]) -> [std::arch::x86_64::__m256i; 8] {
    use std::arch::x86_64::*;
    let rnd14 = _mm256_set1_epi32(1 << 13);
    let r14v = |x: __m256i| _mm256_srai_epi32::<14>(_mm256_add_epi32(x, rnd14));
    let m = |a: __m256i, c: i32| _mm256_mullo_epi32(a, _mm256_set1_epi32(c));
    let add = |a, b| _mm256_add_epi32(a, b);
    let sub = |a, b| _mm256_sub_epi32(a, b);
    let zero = _mm256_setzero_si256();

    let t0a = add(m(v[7], 16305), m(v[0], 1606));
    let t1a = sub(m(v[7], 1606), m(v[0], 16305));
    let t2a = add(m(v[5], 14449), m(v[2], 7723));
    let t3a = sub(m(v[5], 7723), m(v[2], 14449));
    let t4a = add(m(v[3], 10394), m(v[4], 12665));
    let t5a = sub(m(v[3], 12665), m(v[4], 10394));
    let t6a = add(m(v[1], 4756), m(v[6], 15679));
    let t7a = sub(m(v[1], 15679), m(v[6], 4756));

    let t0 = r14v(add(t0a, t4a));
    let t1 = r14v(add(t1a, t5a));
    let t2 = r14v(add(t2a, t6a));
    let t3 = r14v(add(t3a, t7a));
    let t4 = r14v(sub(t0a, t4a));
    let t5 = r14v(sub(t1a, t5a));
    let t6 = r14v(sub(t2a, t6a));
    let t7 = r14v(sub(t3a, t7a));

    let t4b = add(m(t4, 15137), m(t5, 6270));
    let t5b = sub(m(t4, 6270), m(t5, 15137));
    let t6b = sub(m(t7, 15137), m(t6, 6270));
    let t7b = add(m(t7, 6270), m(t6, 15137));

    let o0 = add(t0, t2);
    let o7 = sub(zero, add(t1, t3));
    let t2b = sub(t0, t2);
    let t3b = sub(t1, t3);

    let o1 = sub(zero, r14v(add(t4b, t6b)));
    let o6 = r14v(add(t5b, t7b));
    let t6c = r14v(sub(t4b, t6b));
    let t7c = r14v(sub(t5b, t7b));

    let o3 = sub(zero, r14v(m(add(t2b, t3b), 11585)));
    let o4 = r14v(m(sub(t2b, t3b), 11585));
    let o2 = r14v(m(add(t6c, t7c), 11585));
    let o5 = sub(zero, r14v(m(sub(t6c, t7c), 11585)));
    [o0, o1, o2, o3, o4, o5, o6, o7]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn idct8x8_add_avx2<T: ItxSample>(coefs: &mut [i32], dst: &mut [T], stride: usize, max: i32, first_adst: bool, second_adst: bool) -> bool {
    use std::arch::x86_64::*;
    let cp = coefs.as_mut_ptr();
    let r = [
        _mm256_loadu_si256(cp.cast()),
        _mm256_loadu_si256(cp.add(8).cast()),
        _mm256_loadu_si256(cp.add(16).cast()),
        _mm256_loadu_si256(cp.add(24).cast()),
        _mm256_loadu_si256(cp.add(32).cast()),
        _mm256_loadu_si256(cp.add(40).cast()),
        _mm256_loadu_si256(cp.add(48).cast()),
        _mm256_loadu_si256(cp.add(56).cast()),
    ];
    let mut amax = _mm256_abs_epi32(r[0]);
    for &v in &r[1..] {
        amax = _mm256_max_epi32(amax, _mm256_abs_epi32(v));
    }
    if _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(amax, _mm256_set1_epi32(11000)))) != 0 {
        return false;
    }

    let c11585 = _mm256_set1_epi32(11585);
    let c6270 = _mm256_set1_epi32(6270);
    let c15137 = _mm256_set1_epi32(15137);
    let c3196 = _mm256_set1_epi32(3196);
    let c16069 = _mm256_set1_epi32(16069);
    let c13623 = _mm256_set1_epi32(13623);
    let c9102 = _mm256_set1_epi32(9102);
    let rnd14 = _mm256_set1_epi32(1 << 13);

    macro_rules! r14v {
        ($x:expr) => {
            _mm256_srai_epi32(_mm256_add_epi32($x, rnd14), 14)
        };
    }
    macro_rules! idct8_1d {
        ($v:expr) => {{
            let t0a = r14v!(_mm256_mullo_epi32(_mm256_add_epi32($v[0], $v[4]), c11585));
            let t1a = r14v!(_mm256_mullo_epi32(_mm256_sub_epi32($v[0], $v[4]), c11585));
            let t2a = r14v!(_mm256_sub_epi32(_mm256_mullo_epi32($v[2], c6270), _mm256_mullo_epi32($v[6], c15137)));
            let t3a = r14v!(_mm256_add_epi32(_mm256_mullo_epi32($v[2], c15137), _mm256_mullo_epi32($v[6], c6270)));
            let t4a = r14v!(_mm256_sub_epi32(_mm256_mullo_epi32($v[1], c3196), _mm256_mullo_epi32($v[7], c16069)));
            let t5a = r14v!(_mm256_sub_epi32(_mm256_mullo_epi32($v[5], c13623), _mm256_mullo_epi32($v[3], c9102)));
            let t6a = r14v!(_mm256_add_epi32(_mm256_mullo_epi32($v[5], c9102), _mm256_mullo_epi32($v[3], c13623)));
            let t7a = r14v!(_mm256_add_epi32(_mm256_mullo_epi32($v[1], c16069), _mm256_mullo_epi32($v[7], c3196)));

            let t0 = _mm256_add_epi32(t0a, t3a);
            let t1 = _mm256_add_epi32(t1a, t2a);
            let t2 = _mm256_sub_epi32(t1a, t2a);
            let t3 = _mm256_sub_epi32(t0a, t3a);
            let t4 = _mm256_add_epi32(t4a, t5a);
            let t5b = _mm256_sub_epi32(t4a, t5a);
            let t7 = _mm256_add_epi32(t7a, t6a);
            let t6b = _mm256_sub_epi32(t7a, t6a);

            let t5 = r14v!(_mm256_mullo_epi32(_mm256_sub_epi32(t6b, t5b), c11585));
            let t6 = r14v!(_mm256_mullo_epi32(_mm256_add_epi32(t6b, t5b), c11585));
            [
                _mm256_add_epi32(t0, t7),
                _mm256_add_epi32(t1, t6),
                _mm256_add_epi32(t2, t5),
                _mm256_add_epi32(t3, t4),
                _mm256_sub_epi32(t3, t4),
                _mm256_sub_epi32(t2, t5),
                _mm256_sub_epi32(t1, t6),
                _mm256_sub_epi32(t0, t7),
            ]
        }};
    }

    let o = if first_adst { iadst8_1d_avx2(&r) } else { idct8_1d!(r) };
    if second_adst {
        let mut omax = _mm256_abs_epi32(o[0]);
        for &v in &o[1..] {
            omax = _mm256_max_epi32(omax, _mm256_abs_epi32(v));
        }
        if _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(omax, _mm256_set1_epi32(12000)))) != 0 {
            return false;
        }
    }
    let zero = _mm256_setzero_si256();
    for k in 0..8 {
        _mm256_storeu_si256(cp.add(k * 8).cast(), zero);
    }

    // 8x8 i32 transpose
    let t = transpose8x8_avx2(o);

    let y = if second_adst { iadst8_1d_avx2(&t) } else { idct8_1d!(t) };
    let rnd5 = _mm256_set1_epi32(16);
    let vmax = _mm256_set1_epi32(max);
    let base = dst.as_mut_ptr();
    if T::IS_U8 {
        let base8 = base.cast::<u8>();
        for (j, &yj) in y.iter().enumerate() {
            let p = base8.add(j * stride);
            let res = _mm256_srai_epi32(_mm256_add_epi32(yj, rnd5), 5);
            let cur = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p.cast()));
            let sum = _mm256_add_epi32(cur, res);
            let p16 = _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(sum, sum)));
            _mm_storel_epi64(p.cast(), _mm_packus_epi16(p16, p16));
        }
    } else {
        let base16 = base.cast::<u16>();
        for (j, &yj) in y.iter().enumerate() {
            let p = base16.add(j * stride);
            let res = _mm256_srai_epi32(_mm256_add_epi32(yj, rnd5), 5);
            let cur = _mm256_cvtepu16_epi32(_mm_loadu_si128(p.cast()));
            let sum = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(cur, res), zero), vmax);
            let packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(sum, sum), 0xD8);
            _mm_storeu_si128(p.cast(), _mm256_castsi256_si128(packed));
        }
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn transpose8x8_avx2(o: [std::arch::x86_64::__m256i; 8]) -> [std::arch::x86_64::__m256i; 8] {
    use std::arch::x86_64::*;
    let u0 = _mm256_unpacklo_epi32(o[0], o[1]);
    let u1 = _mm256_unpackhi_epi32(o[0], o[1]);
    let u2 = _mm256_unpacklo_epi32(o[2], o[3]);
    let u3 = _mm256_unpackhi_epi32(o[2], o[3]);
    let u4 = _mm256_unpacklo_epi32(o[4], o[5]);
    let u5 = _mm256_unpackhi_epi32(o[4], o[5]);
    let u6 = _mm256_unpacklo_epi32(o[6], o[7]);
    let u7 = _mm256_unpackhi_epi32(o[6], o[7]);

    let w0 = _mm256_unpacklo_epi64(u0, u2);
    let w1 = _mm256_unpackhi_epi64(u0, u2);
    let w2 = _mm256_unpacklo_epi64(u1, u3);
    let w3 = _mm256_unpackhi_epi64(u1, u3);
    let w4 = _mm256_unpacklo_epi64(u4, u6);
    let w5 = _mm256_unpackhi_epi64(u4, u6);
    let w6 = _mm256_unpacklo_epi64(u5, u7);
    let w7 = _mm256_unpackhi_epi64(u5, u7);

    [
        _mm256_permute2x128_si256(w0, w4, 0x20),
        _mm256_permute2x128_si256(w1, w5, 0x20),
        _mm256_permute2x128_si256(w2, w6, 0x20),
        _mm256_permute2x128_si256(w3, w7, 0x20),
        _mm256_permute2x128_si256(w0, w4, 0x31),
        _mm256_permute2x128_si256(w1, w5, 0x31),
        _mm256_permute2x128_si256(w2, w6, 0x31),
        _mm256_permute2x128_si256(w3, w7, 0x31),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn idct16_1d_avx2(v: &[std::arch::x86_64::__m256i; 16]) -> [std::arch::x86_64::__m256i; 16] {
    use std::arch::x86_64::*;
    let rnd14 = _mm256_set1_epi32(1 << 13);
    let r14v = |x: __m256i| _mm256_srai_epi32::<14>(_mm256_add_epi32(x, rnd14));
    let m = |a: __m256i, c: i32| _mm256_mullo_epi32(a, _mm256_set1_epi32(c));
    let add = |a, b| _mm256_add_epi32(a, b);
    let sub = |a, b| _mm256_sub_epi32(a, b);
    let zero = _mm256_setzero_si256();

    let mut t0a = r14v(m(add(v[0], v[8]), 11585));
    let mut t1a = r14v(m(sub(v[0], v[8]), 11585));
    let mut t2a = r14v(sub(m(v[4], 6270), m(v[12], 15137)));
    let mut t3a = r14v(add(m(v[4], 15137), m(v[12], 6270)));
    let t4a = r14v(sub(m(v[2], 3196), m(v[14], 16069)));
    let t7a = r14v(add(m(v[2], 16069), m(v[14], 3196)));
    let mut t5a = r14v(sub(m(v[10], 13623), m(v[6], 9102)));
    let mut t6a = r14v(add(m(v[10], 9102), m(v[6], 13623)));
    let mut t8a = r14v(sub(m(v[1], 1606), m(v[15], 16305)));
    let mut t15a = r14v(add(m(v[1], 16305), m(v[15], 1606)));
    let mut t9a = r14v(sub(m(v[9], 12665), m(v[7], 10394)));
    let mut t14a = r14v(add(m(v[9], 10394), m(v[7], 12665)));
    let mut t10a = r14v(sub(m(v[5], 7723), m(v[11], 14449)));
    let mut t13a = r14v(add(m(v[5], 14449), m(v[11], 7723)));
    let mut t11a = r14v(sub(m(v[13], 15679), m(v[3], 4756)));
    let mut t12a = r14v(add(m(v[13], 4756), m(v[3], 15679)));

    let t0 = add(t0a, t3a);
    let t1 = add(t1a, t2a);
    let t2 = sub(t1a, t2a);
    let t3 = sub(t0a, t3a);
    let mut t4 = add(t4a, t5a);
    let mut t5 = sub(t4a, t5a);
    let mut t6 = sub(t7a, t6a);
    let mut t7 = add(t7a, t6a);
    let t8 = add(t8a, t9a);
    let mut t9 = sub(t8a, t9a);
    let mut t10 = sub(t11a, t10a);
    let mut t11 = add(t11a, t10a);
    let mut t12 = add(t12a, t13a);
    let mut t13 = sub(t12a, t13a);
    let mut t14 = sub(t15a, t14a);
    let t15 = add(t15a, t14a);

    t5a = r14v(m(sub(t6, t5), 11585));
    t6a = r14v(m(add(t6, t5), 11585));
    t9a = r14v(sub(m(t14, 6270), m(t9, 15137)));
    t14a = r14v(add(m(t14, 15137), m(t9, 6270)));
    t10a = r14v(sub(zero, add(m(t13, 15137), m(t10, 6270))));
    t13a = r14v(sub(m(t13, 6270), m(t10, 15137)));

    t0a = add(t0, t7);
    t1a = add(t1, t6a);
    t2a = add(t2, t5a);
    t3a = add(t3, t4);
    t4 = sub(t3, t4);
    t5 = sub(t2, t5a);
    t6 = sub(t1, t6a);
    t7 = sub(t0, t7);
    t8a = add(t8, t11);
    t9 = add(t9a, t10a);
    t10 = sub(t9a, t10a);
    t11a = sub(t8, t11);
    t12a = sub(t15, t12);
    t13 = sub(t14a, t13a);
    t14 = add(t14a, t13a);
    t15a = add(t15, t12);

    t10a = r14v(m(sub(t13, t10), 11585));
    t13a = r14v(m(add(t13, t10), 11585));
    t11 = r14v(m(sub(t12a, t11a), 11585));
    t12 = r14v(m(add(t12a, t11a), 11585));

    [
        add(t0a, t15a),
        add(t1a, t14),
        add(t2a, t13a),
        add(t3a, t12),
        add(t4, t11),
        add(t5, t10a),
        add(t6, t9),
        add(t7, t8a),
        sub(t7, t8a),
        sub(t6, t9),
        sub(t5, t10a),
        sub(t4, t11),
        sub(t3a, t12),
        sub(t2a, t13a),
        sub(t1a, t14),
        sub(t0a, t15a),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn idct16_1d_8in_avx2(v: &[std::arch::x86_64::__m256i; 8]) -> [std::arch::x86_64::__m256i; 16] {
    use std::arch::x86_64::*;
    let rnd14 = _mm256_set1_epi32(1 << 13);
    let r14v = |x: __m256i| _mm256_srai_epi32::<14>(_mm256_add_epi32(x, rnd14));
    let m = |a: __m256i, c: i32| _mm256_mullo_epi32(a, _mm256_set1_epi32(c));
    let add = |a, b| _mm256_add_epi32(a, b);
    let sub = |a, b| _mm256_sub_epi32(a, b);
    let zero = _mm256_setzero_si256();

    let mut t0a = r14v(m(v[0], 11585));
    let mut t1a = t0a;
    let mut t2a = r14v(m(v[4], 6270));
    let mut t3a = r14v(m(v[4], 15137));
    let t4a = r14v(m(v[2], 3196));
    let t7a = r14v(m(v[2], 16069));
    let mut t5a = r14v(sub(zero, m(v[6], 9102)));
    let mut t6a = r14v(m(v[6], 13623));
    let mut t8a = r14v(m(v[1], 1606));
    let mut t15a = r14v(m(v[1], 16305));
    let mut t9a = r14v(sub(zero, m(v[7], 10394)));
    let mut t14a = r14v(m(v[7], 12665));
    let mut t10a = r14v(m(v[5], 7723));
    let mut t13a = r14v(m(v[5], 14449));
    let mut t11a = r14v(sub(zero, m(v[3], 4756)));
    let mut t12a = r14v(m(v[3], 15679));

    let t0 = add(t0a, t3a);
    let t1 = add(t1a, t2a);
    let t2 = sub(t1a, t2a);
    let t3 = sub(t0a, t3a);
    let mut t4 = add(t4a, t5a);
    let mut t5 = sub(t4a, t5a);
    let mut t6 = sub(t7a, t6a);
    let mut t7 = add(t7a, t6a);
    let t8 = add(t8a, t9a);
    let mut t9 = sub(t8a, t9a);
    let mut t10 = sub(t11a, t10a);
    let mut t11 = add(t11a, t10a);
    let mut t12 = add(t12a, t13a);
    let mut t13 = sub(t12a, t13a);
    let mut t14 = sub(t15a, t14a);
    let t15 = add(t15a, t14a);

    t5a = r14v(m(sub(t6, t5), 11585));
    t6a = r14v(m(add(t6, t5), 11585));
    t9a = r14v(sub(m(t14, 6270), m(t9, 15137)));
    t14a = r14v(add(m(t14, 15137), m(t9, 6270)));
    t10a = r14v(sub(zero, add(m(t13, 15137), m(t10, 6270))));
    t13a = r14v(sub(m(t13, 6270), m(t10, 15137)));

    t0a = add(t0, t7);
    t1a = add(t1, t6a);
    t2a = add(t2, t5a);
    t3a = add(t3, t4);
    t4 = sub(t3, t4);
    t5 = sub(t2, t5a);
    t6 = sub(t1, t6a);
    t7 = sub(t0, t7);
    t8a = add(t8, t11);
    t9 = add(t9a, t10a);
    t10 = sub(t9a, t10a);
    t11a = sub(t8, t11);
    t12a = sub(t15, t12);
    t13 = sub(t14a, t13a);
    t14 = add(t14a, t13a);
    t15a = add(t15, t12);

    t10a = r14v(m(sub(t13, t10), 11585));
    t13a = r14v(m(add(t13, t10), 11585));
    t11 = r14v(m(sub(t12a, t11a), 11585));
    t12 = r14v(m(add(t12a, t11a), 11585));

    [
        add(t0a, t15a),
        add(t1a, t14),
        add(t2a, t13a),
        add(t3a, t12),
        add(t4, t11),
        add(t5, t10a),
        add(t6, t9),
        add(t7, t8a),
        sub(t7, t8a),
        sub(t6, t9),
        sub(t5, t10a),
        sub(t4, t11),
        sub(t3a, t12),
        sub(t2a, t13a),
        sub(t1a, t14),
        sub(t0a, t15a),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn iadst16_1d_avx2(v: &[std::arch::x86_64::__m256i; 16]) -> [std::arch::x86_64::__m256i; 16] {
    use std::arch::x86_64::*;
    let rnd14 = _mm256_set1_epi32(1 << 13);
    let r14v = |x: __m256i| _mm256_srai_epi32::<14>(_mm256_add_epi32(x, rnd14));
    let m = |a: __m256i, c: i32| _mm256_mullo_epi32(a, _mm256_set1_epi32(c));
    let add = |a, b| _mm256_add_epi32(a, b);
    let sub = |a, b| _mm256_sub_epi32(a, b);
    let zero = _mm256_setzero_si256();

    let mut t0 = add(m(v[15], 16364), m(v[0], 804));
    let mut t1 = sub(m(v[15], 804), m(v[0], 16364));
    let mut t2 = add(m(v[13], 15893), m(v[2], 3981));
    let mut t3 = sub(m(v[13], 3981), m(v[2], 15893));
    let mut t4 = add(m(v[11], 14811), m(v[4], 7005));
    let mut t5 = sub(m(v[11], 7005), m(v[4], 14811));
    let mut t6 = add(m(v[9], 13160), m(v[6], 9760));
    let mut t7 = sub(m(v[9], 9760), m(v[6], 13160));
    let mut t8 = add(m(v[7], 11003), m(v[8], 12140));
    let mut t9 = sub(m(v[7], 12140), m(v[8], 11003));
    let mut t10 = add(m(v[5], 8423), m(v[10], 14053));
    let mut t11 = sub(m(v[5], 14053), m(v[10], 8423));
    let mut t12 = add(m(v[3], 5520), m(v[12], 15426));
    let mut t13 = sub(m(v[3], 15426), m(v[12], 5520));
    let mut t14 = add(m(v[1], 2404), m(v[14], 16207));
    let mut t15 = sub(m(v[1], 16207), m(v[14], 2404));

    let t0a = r14v(add(t0, t8));
    let t1a = r14v(add(t1, t9));
    let t2a = r14v(add(t2, t10));
    let t3a = r14v(add(t3, t11));
    let mut t4a = r14v(add(t4, t12));
    let mut t5a = r14v(add(t5, t13));
    let mut t6a = r14v(add(t6, t14));
    let mut t7a = r14v(add(t7, t15));
    let mut t8a = r14v(sub(t0, t8));
    let mut t9a = r14v(sub(t1, t9));
    let mut t10a = r14v(sub(t2, t10));
    let mut t11a = r14v(sub(t3, t11));
    let mut t12a = r14v(sub(t4, t12));
    let mut t13a = r14v(sub(t5, t13));
    let mut t14a = r14v(sub(t6, t14));
    let mut t15a = r14v(sub(t7, t15));

    t8 = add(m(t8a, 16069), m(t9a, 3196));
    t9 = sub(m(t8a, 3196), m(t9a, 16069));
    t10 = add(m(t10a, 9102), m(t11a, 13623));
    t11 = sub(m(t10a, 13623), m(t11a, 9102));
    t12 = sub(m(t13a, 16069), m(t12a, 3196));
    t13 = add(m(t13a, 3196), m(t12a, 16069));
    t14 = sub(m(t15a, 9102), m(t14a, 13623));
    t15 = add(m(t15a, 13623), m(t14a, 9102));

    t0 = add(t0a, t4a);
    t1 = add(t1a, t5a);
    t2 = add(t2a, t6a);
    t3 = add(t3a, t7a);
    t4 = sub(t0a, t4a);
    t5 = sub(t1a, t5a);
    t6 = sub(t2a, t6a);
    t7 = sub(t3a, t7a);
    t8a = r14v(add(t8, t12));
    t9a = r14v(add(t9, t13));
    t10a = r14v(add(t10, t14));
    t11a = r14v(add(t11, t15));
    t12a = r14v(sub(t8, t12));
    t13a = r14v(sub(t9, t13));
    t14a = r14v(sub(t10, t14));
    t15a = r14v(sub(t11, t15));

    t4a = add(m(t4, 15137), m(t5, 6270));
    t5a = sub(m(t4, 6270), m(t5, 15137));
    t6a = sub(m(t7, 15137), m(t6, 6270));
    t7a = add(m(t7, 6270), m(t6, 15137));
    t12 = add(m(t12a, 15137), m(t13a, 6270));
    t13 = sub(m(t12a, 6270), m(t13a, 15137));
    t14 = sub(m(t15a, 15137), m(t14a, 6270));
    t15 = add(m(t15a, 6270), m(t14a, 15137));

    let o0 = add(t0, t2);
    let o15 = sub(zero, add(t1, t3));
    let t2b = sub(t0, t2);
    let t3b = sub(t1, t3);
    let o3 = sub(zero, r14v(add(t4a, t6a)));
    let o12 = r14v(add(t5a, t7a));
    t6 = r14v(sub(t4a, t6a));
    t7 = r14v(sub(t5a, t7a));
    let o1 = sub(zero, add(t8a, t10a));
    let o14 = add(t9a, t11a);
    t10 = sub(t8a, t10a);
    t11 = sub(t9a, t11a);
    let o2 = r14v(add(t12, t14));
    let o13 = sub(zero, r14v(add(t13, t15)));
    let t14b = r14v(sub(t12, t14));
    let t15b = r14v(sub(t13, t15));

    let o7 = r14v(m(sub(zero, add(t2b, t3b)), 11585));
    let o8 = r14v(m(sub(t2b, t3b), 11585));
    let o4 = r14v(m(add(t7, t6), 11585));
    let o11 = r14v(m(sub(t7, t6), 11585));
    let o6 = r14v(m(add(t11, t10), 11585));
    let o9 = r14v(m(sub(t11, t10), 11585));
    let o5 = r14v(m(sub(zero, add(t14b, t15b)), 11585));
    let o10 = r14v(m(sub(t14b, t15b), 11585));

    [o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn idct16x16_add_avx2<T: ItxSample>(
    coefs: &mut [i32],
    dst: &mut [T],
    stride: usize,
    max: i32,
    eob: usize,
    first_adst: bool,
    second_adst: bool,
) -> bool {
    use std::arch::x86_64::*;
    let cp = coefs.as_mut_ptr();
    let zero = _mm256_setzero_si256();
    let rnd6 = _mm256_set1_epi32(32);
    let vmax = _mm256_set1_epi32(max);

    // Fast path: DCT_DCT with eob <= 38 has all non-zero coefficients inside the top-left 8x8.
    if !first_adst && !second_adst && eob <= 38 {
        let lim = _mm256_set1_epi32(8000);
        let mut s0 = [zero; 8];
        let mut amax = zero;
        for r in 0..8 {
            let a = _mm256_loadu_si256(cp.add(r * 16).cast());
            s0[r] = a;
            amax = _mm256_max_epi32(amax, _mm256_abs_epi32(a));
        }
        if _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(amax, lim))) != 0 {
            return false;
        }
        for r in 0..8 {
            _mm256_storeu_si256(cp.add(r * 16).cast(), zero);
        }
        let o0 = idct16_1d_8in_avx2(&s0);
        let tl = transpose8x8_avx2([o0[0], o0[1], o0[2], o0[3], o0[4], o0[5], o0[6], o0[7]]);
        let bl = transpose8x8_avx2([o0[8], o0[9], o0[10], o0[11], o0[12], o0[13], o0[14], o0[15]]);
        let y0 = idct16_1d_8in_avx2(&tl);
        let y1 = idct16_1d_8in_avx2(&bl);
        let base = dst.as_mut_ptr();
        if T::IS_U8 {
            let base8 = base.cast::<u8>();
            for j in 0..16 {
                let p = base8.add(j * stride);
                let r0 = _mm256_srai_epi32::<6>(_mm256_add_epi32(y0[j], rnd6));
                let r1 = _mm256_srai_epi32::<6>(_mm256_add_epi32(y1[j], rnd6));
                let raw = _mm_loadu_si128(p.cast());
                let c0 = _mm256_cvtepu8_epi32(raw);
                let c1 = _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(raw));
                let sum0 = _mm256_add_epi32(c0, r0);
                let sum1 = _mm256_add_epi32(c1, r1);
                let p16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(sum0, sum1));
                let lo = _mm256_castsi256_si128(p16);
                let hi = _mm256_extracti128_si256::<1>(p16);
                _mm_storeu_si128(p.cast(), _mm_packus_epi16(lo, hi));
            }
        } else {
            let base16 = base.cast::<u16>();
            for j in 0..16 {
                let p = base16.add(j * stride);
                let r0 = _mm256_srai_epi32::<6>(_mm256_add_epi32(y0[j], rnd6));
                let r1 = _mm256_srai_epi32::<6>(_mm256_add_epi32(y1[j], rnd6));
                let c0 = _mm256_cvtepu16_epi32(_mm_loadu_si128(p.cast()));
                let c1 = _mm256_cvtepu16_epi32(_mm_loadu_si128(p.add(8).cast()));
                let sum0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(c0, r0), zero), vmax);
                let sum1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(c1, r1), zero), vmax);
                let pk = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(sum0, sum1));
                _mm256_storeu_si256(p.cast(), pk);
            }
        }
        return true;
    }

    let lim = _mm256_set1_epi32(if first_adst || second_adst { 6000 } else { 8000 });
    let mut s0 = [zero; 16];
    let mut s1 = [zero; 16];
    let mut amax = zero;
    let mut or0 = zero;
    let mut or1 = zero;
    for r in 0..16 {
        let a = _mm256_loadu_si256(cp.add(r * 16).cast());
        let b = _mm256_loadu_si256(cp.add(r * 16 + 8).cast());
        s0[r] = a;
        s1[r] = b;
        or0 = _mm256_or_si256(or0, a);
        or1 = _mm256_or_si256(or1, b);
        amax = _mm256_max_epi32(amax, _mm256_max_epi32(_mm256_abs_epi32(a), _mm256_abs_epi32(b)));
    }
    if _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(amax, lim))) != 0 {
        return false;
    }

    let has0 = _mm256_testz_si256(or0, or0) == 0;
    let has1 = _mm256_testz_si256(or1, or1) == 0;
    let o0 = if has0 {
        if first_adst { iadst16_1d_avx2(&s0) } else { idct16_1d_avx2(&s0) }
    } else {
        [zero; 16]
    };
    let o1 = if has1 {
        if first_adst { iadst16_1d_avx2(&s1) } else { idct16_1d_avx2(&s1) }
    } else {
        [zero; 16]
    };
    if second_adst {
        let mut omax = zero;
        if has0 {
            for &v in &o0 {
                omax = _mm256_max_epi32(omax, _mm256_abs_epi32(v));
            }
        }
        if has1 {
            for &v in &o1 {
                omax = _mm256_max_epi32(omax, _mm256_abs_epi32(v));
            }
        }
        if _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(omax, lim))) != 0 {
            return false;
        }
    }
    for r in 0..16 {
        _mm256_storeu_si256(cp.add(r * 16).cast(), zero);
        _mm256_storeu_si256(cp.add(r * 16 + 8).cast(), zero);
    }

    // 16x16 transpose via four 8x8 transposes (skipping empty column strips).
    let tl = if has0 { transpose8x8_avx2([o0[0], o0[1], o0[2], o0[3], o0[4], o0[5], o0[6], o0[7]]) } else { [zero; 8] };
    let bl = if has0 { transpose8x8_avx2([o0[8], o0[9], o0[10], o0[11], o0[12], o0[13], o0[14], o0[15]]) } else { [zero; 8] };
    let tr = if has1 { transpose8x8_avx2([o1[0], o1[1], o1[2], o1[3], o1[4], o1[5], o1[6], o1[7]]) } else { [zero; 8] };
    let br = if has1 { transpose8x8_avx2([o1[8], o1[9], o1[10], o1[11], o1[12], o1[13], o1[14], o1[15]]) } else { [zero; 8] };

    let (y0, y1) = if !second_adst && !has1 {
        (idct16_1d_8in_avx2(&tl), idct16_1d_8in_avx2(&bl))
    } else {
        let t0 = [tl[0], tl[1], tl[2], tl[3], tl[4], tl[5], tl[6], tl[7], tr[0], tr[1], tr[2], tr[3], tr[4], tr[5], tr[6], tr[7]];
        let t1 = [bl[0], bl[1], bl[2], bl[3], bl[4], bl[5], bl[6], bl[7], br[0], br[1], br[2], br[3], br[4], br[5], br[6], br[7]];
        if second_adst {
            (iadst16_1d_avx2(&t0), iadst16_1d_avx2(&t1))
        } else {
            (idct16_1d_avx2(&t0), idct16_1d_avx2(&t1))
        }
    };

    let base = dst.as_mut_ptr();
    if T::IS_U8 {
        let base8 = base.cast::<u8>();
        for j in 0..16 {
            let p = base8.add(j * stride);
            let r0 = _mm256_srai_epi32::<6>(_mm256_add_epi32(y0[j], rnd6));
            let r1 = _mm256_srai_epi32::<6>(_mm256_add_epi32(y1[j], rnd6));
            let raw = _mm_loadu_si128(p.cast());
            let c0 = _mm256_cvtepu8_epi32(raw);
            let c1 = _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(raw));
            let sum0 = _mm256_add_epi32(c0, r0);
            let sum1 = _mm256_add_epi32(c1, r1);
            let p16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(sum0, sum1));
            let lo = _mm256_castsi256_si128(p16);
            let hi = _mm256_extracti128_si256::<1>(p16);
            _mm_storeu_si128(p.cast(), _mm_packus_epi16(lo, hi));
        }
    } else {
        let base16 = base.cast::<u16>();
        for j in 0..16 {
            let p = base16.add(j * stride);
            let r0 = _mm256_srai_epi32::<6>(_mm256_add_epi32(y0[j], rnd6));
            let r1 = _mm256_srai_epi32::<6>(_mm256_add_epi32(y1[j], rnd6));
            let c0 = _mm256_cvtepu16_epi32(_mm_loadu_si128(p.cast()));
            let c1 = _mm256_cvtepu16_epi32(_mm_loadu_si128(p.add(8).cast()));
            let sum0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(c0, r0), zero), vmax);
            let sum1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(c1, r1), zero), vmax);
            let pk = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(sum0, sum1));
            _mm256_storeu_si256(p.cast(), pk);
        }
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn idct32_1d_avx2(v: &[std::arch::x86_64::__m256i; 32]) -> [std::arch::x86_64::__m256i; 32] {
    use std::arch::x86_64::*;
    let rnd14 = _mm256_set1_epi32(1 << 13);
    let r14v = |x: __m256i| _mm256_srai_epi32::<14>(_mm256_add_epi32(x, rnd14));
    let m = |a: __m256i, c: i32| _mm256_mullo_epi32(a, _mm256_set1_epi32(c));
    let add = |a, b| _mm256_add_epi32(a, b);
    let sub = |a, b| _mm256_sub_epi32(a, b);
    let zero = _mm256_setzero_si256();

    let mut t0a = r14v(m(add(v[0], v[16]), 11585));
    let mut t1a = r14v(m(sub(v[0], v[16]), 11585));
    let mut t2a = r14v(sub(m(v[8], 6270), m(v[24], 15137)));
    let mut t3a = r14v(add(m(v[8], 15137), m(v[24], 6270)));
    let mut t4a = r14v(sub(m(v[4], 3196), m(v[28], 16069)));
    let mut t7a = r14v(add(m(v[4], 16069), m(v[28], 3196)));
    let mut t5a = r14v(sub(m(v[20], 13623), m(v[12], 9102)));
    let mut t6a = r14v(add(m(v[20], 9102), m(v[12], 13623)));
    let mut t8a = r14v(sub(m(v[2], 1606), m(v[30], 16305)));
    let mut t15a = r14v(add(m(v[2], 16305), m(v[30], 1606)));
    let mut t9a = r14v(sub(m(v[18], 12665), m(v[14], 10394)));
    let mut t14a = r14v(add(m(v[18], 10394), m(v[14], 12665)));
    let mut t10a = r14v(sub(m(v[10], 7723), m(v[22], 14449)));
    let mut t13a = r14v(add(m(v[10], 14449), m(v[22], 7723)));
    let mut t11a = r14v(sub(m(v[26], 15679), m(v[6], 4756)));
    let mut t12a = r14v(add(m(v[26], 4756), m(v[6], 15679)));
    let mut t16a = r14v(sub(m(v[1], 804), m(v[31], 16364)));
    let mut t31a = r14v(add(m(v[1], 16364), m(v[31], 804)));
    let mut t17a = r14v(sub(m(v[17], 12140), m(v[15], 11003)));
    let mut t30a = r14v(add(m(v[17], 11003), m(v[15], 12140)));
    let mut t18a = r14v(sub(m(v[9], 7005), m(v[23], 14811)));
    let mut t29a = r14v(add(m(v[9], 14811), m(v[23], 7005)));
    let mut t19a = r14v(sub(m(v[25], 15426), m(v[7], 5520)));
    let mut t28a = r14v(add(m(v[25], 5520), m(v[7], 15426)));
    let mut t20a = r14v(sub(m(v[5], 3981), m(v[27], 15893)));
    let mut t27a = r14v(add(m(v[5], 15893), m(v[27], 3981)));
    let mut t21a = r14v(sub(m(v[21], 14053), m(v[11], 8423)));
    let mut t26a = r14v(add(m(v[21], 8423), m(v[11], 14053)));
    let mut t22a = r14v(sub(m(v[13], 9760), m(v[19], 13160)));
    let mut t25a = r14v(add(m(v[13], 13160), m(v[19], 9760)));
    let mut t23a = r14v(sub(m(v[29], 16207), m(v[3], 2404)));
    let mut t24a = r14v(add(m(v[29], 2404), m(v[3], 16207)));

    let mut t0 = add(t0a, t3a);
    let mut t1 = add(t1a, t2a);
    let mut t2 = sub(t1a, t2a);
    let mut t3 = sub(t0a, t3a);
    let mut t4 = add(t4a, t5a);
    let mut t5 = sub(t4a, t5a);
    let mut t6 = sub(t7a, t6a);
    let mut t7 = add(t7a, t6a);
    let mut t8 = add(t8a, t9a);
    let mut t9 = sub(t8a, t9a);
    let mut t10 = sub(t11a, t10a);
    let mut t11 = add(t11a, t10a);
    let mut t12 = add(t12a, t13a);
    let mut t13 = sub(t12a, t13a);
    let mut t14 = sub(t15a, t14a);
    let mut t15 = add(t15a, t14a);
    let mut t16 = add(t16a, t17a);
    let mut t17 = sub(t16a, t17a);
    let mut t18 = sub(t19a, t18a);
    let mut t19 = add(t19a, t18a);
    let mut t20 = add(t20a, t21a);
    let mut t21 = sub(t20a, t21a);
    let mut t22 = sub(t23a, t22a);
    let mut t23 = add(t23a, t22a);
    let mut t24 = add(t24a, t25a);
    let mut t25 = sub(t24a, t25a);
    let mut t26 = sub(t27a, t26a);
    let mut t27 = add(t27a, t26a);
    let mut t28 = add(t28a, t29a);
    let mut t29 = sub(t28a, t29a);
    let mut t30 = sub(t31a, t30a);
    let mut t31 = add(t31a, t30a);

    t5a = r14v(m(sub(t6, t5), 11585));
    t6a = r14v(m(add(t6, t5), 11585));
    t9a = r14v(sub(m(t14, 6270), m(t9, 15137)));
    t14a = r14v(add(m(t14, 15137), m(t9, 6270)));
    t10a = r14v(sub(zero, add(m(t13, 15137), m(t10, 6270))));
    t13a = r14v(sub(m(t13, 6270), m(t10, 15137)));
    t17a = r14v(sub(m(t30, 3196), m(t17, 16069)));
    t30a = r14v(add(m(t30, 16069), m(t17, 3196)));
    t18a = r14v(sub(zero, add(m(t29, 16069), m(t18, 3196))));
    t29a = r14v(sub(m(t29, 3196), m(t18, 16069)));
    t21a = r14v(sub(m(t26, 13623), m(t21, 9102)));
    t26a = r14v(add(m(t26, 9102), m(t21, 13623)));
    t22a = r14v(sub(zero, add(m(t25, 9102), m(t22, 13623))));
    t25a = r14v(sub(m(t25, 13623), m(t22, 9102)));

    t0a = add(t0, t7);
    t1a = add(t1, t6a);
    t2a = add(t2, t5a);
    t3a = add(t3, t4);
    t4a = sub(t3, t4);
    t5 = sub(t2, t5a);
    t6 = sub(t1, t6a);
    t7a = sub(t0, t7);
    t8a = add(t8, t11);
    t9 = add(t9a, t10a);
    t10 = sub(t9a, t10a);
    t11a = sub(t8, t11);
    t12a = sub(t15, t12);
    t13 = sub(t14a, t13a);
    t14 = add(t14a, t13a);
    t15a = add(t15, t12);
    t16a = add(t16, t19);
    t17 = add(t17a, t18a);
    t18 = sub(t17a, t18a);
    t19a = sub(t16, t19);
    t20a = sub(t23, t20);
    t21 = sub(t22a, t21a);
    t22 = add(t22a, t21a);
    t23a = add(t23, t20);
    t24a = add(t24, t27);
    t25 = add(t25a, t26a);
    t26 = sub(t25a, t26a);
    t27a = sub(t24, t27);
    t28a = sub(t31, t28);
    t29 = sub(t30a, t29a);
    t30 = add(t30a, t29a);
    t31a = add(t31, t28);

    t10a = r14v(m(sub(t13, t10), 11585));
    t13a = r14v(m(add(t13, t10), 11585));
    t11 = r14v(m(sub(t12a, t11a), 11585));
    t12 = r14v(m(add(t12a, t11a), 11585));
    t18a = r14v(sub(m(t29, 6270), m(t18, 15137)));
    t29a = r14v(add(m(t29, 15137), m(t18, 6270)));
    t19 = r14v(sub(m(t28a, 6270), m(t19a, 15137)));
    t28 = r14v(add(m(t28a, 15137), m(t19a, 6270)));
    t20 = r14v(sub(zero, add(m(t27a, 15137), m(t20a, 6270))));
    t27 = r14v(sub(m(t27a, 6270), m(t20a, 15137)));
    t21a = r14v(sub(zero, add(m(t26, 15137), m(t21, 6270))));
    t26a = r14v(sub(m(t26, 6270), m(t21, 15137)));

    t0 = add(t0a, t15a);
    t1 = add(t1a, t14);
    t2 = add(t2a, t13a);
    t3 = add(t3a, t12);
    t4 = add(t4a, t11);
    t5a = add(t5, t10a);
    t6a = add(t6, t9);
    t7 = add(t7a, t8a);
    t8 = sub(t7a, t8a);
    t9a = sub(t6, t9);
    t10 = sub(t5, t10a);
    t11a = sub(t4a, t11);
    t12a = sub(t3a, t12);
    t13 = sub(t2a, t13a);
    t14a = sub(t1a, t14);
    t15 = sub(t0a, t15a);
    t16 = add(t16a, t23a);
    t17a = add(t17, t22);
    t18 = add(t18a, t21a);
    t19a = add(t19, t20);
    t20a = sub(t19, t20);
    t21 = sub(t18a, t21a);
    t22a = sub(t17, t22);
    t23 = sub(t16a, t23a);
    t24 = sub(t31a, t24a);
    t25a = sub(t30, t25);
    t26 = sub(t29a, t26a);
    t27a = sub(t28, t27);
    t28a = add(t28, t27);
    t29 = add(t29a, t26a);
    t30a = add(t30, t25);
    t31 = add(t31a, t24a);

    t20 = r14v(m(sub(t27a, t20a), 11585));
    t27 = r14v(m(add(t27a, t20a), 11585));
    t21a = r14v(m(sub(t26, t21), 11585));
    t26a = r14v(m(add(t26, t21), 11585));
    t22 = r14v(m(sub(t25a, t22a), 11585));
    t25 = r14v(m(add(t25a, t22a), 11585));
    t23a = r14v(m(sub(t24, t23), 11585));
    t24a = r14v(m(add(t24, t23), 11585));

    [
        add(t0, t31),
        add(t1, t30a),
        add(t2, t29),
        add(t3, t28a),
        add(t4, t27),
        add(t5a, t26a),
        add(t6a, t25),
        add(t7, t24a),
        add(t8, t23a),
        add(t9a, t22),
        add(t10, t21a),
        add(t11a, t20),
        add(t12a, t19a),
        add(t13, t18),
        add(t14a, t17a),
        add(t15, t16),
        sub(t15, t16),
        sub(t14a, t17a),
        sub(t13, t18),
        sub(t12a, t19a),
        sub(t11a, t20),
        sub(t10, t21a),
        sub(t9a, t22),
        sub(t8, t23a),
        sub(t7, t24a),
        sub(t6a, t25),
        sub(t5a, t26a),
        sub(t4, t27),
        sub(t3, t28a),
        sub(t2, t29),
        sub(t1, t30a),
        sub(t0, t31),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn idct32_1d_8in_avx2(v: &[std::arch::x86_64::__m256i; 8]) -> [std::arch::x86_64::__m256i; 32] {
    use std::arch::x86_64::*;
    let rnd14 = _mm256_set1_epi32(1 << 13);
    let r14v = |x: __m256i| _mm256_srai_epi32::<14>(_mm256_add_epi32(x, rnd14));
    let m = |a: __m256i, c: i32| _mm256_mullo_epi32(a, _mm256_set1_epi32(c));
    let add = |a, b| _mm256_add_epi32(a, b);
    let sub = |a, b| _mm256_sub_epi32(a, b);
    let zero = _mm256_setzero_si256();

    let mut t0a = r14v(m(v[0], 11585));
    let mut t4a = r14v(m(v[4], 3196));
    let mut t7a = r14v(m(v[4], 16069));
    let mut t8a = r14v(m(v[2], 1606));
    let mut t15a = r14v(m(v[2], 16305));
    let mut t11a = r14v(sub(zero, m(v[6], 4756)));
    let mut t12a = r14v(m(v[6], 15679));
    let mut t16a = r14v(m(v[1], 804));
    let mut t31a = r14v(m(v[1], 16364));
    let mut t19a = r14v(sub(zero, m(v[7], 5520)));
    let mut t28a = r14v(m(v[7], 15426));
    let mut t20a = r14v(m(v[5], 3981));
    let mut t27a = r14v(m(v[5], 15893));
    let mut t23a = r14v(sub(zero, m(v[3], 2404)));
    let mut t24a = r14v(m(v[3], 16207));

    // With v[8..32] == 0, stage-2 butterfly inputs collapse cleanly.
    let mut t0 = t0a;
    let mut t1 = t0a;
    let mut t2 = t0a;
    let mut t3 = t0a;
    let mut t4 = t4a;
    let mut t5 = t4a;
    let mut t6 = t7a;
    let mut t7 = t7a;
    let mut t8 = t8a;
    let mut t9 = t8a;
    let mut t10 = t11a;
    let mut t11 = t11a;
    let mut t12 = t12a;
    let mut t13 = t12a;
    let mut t14 = t15a;
    let mut t15 = t15a;
    let mut t16 = t16a;
    let mut t17 = t16a;
    let mut t18 = t19a;
    let mut t19 = t19a;
    let mut t20 = t20a;
    let mut t21 = t20a;
    let mut t22 = t23a;
    let mut t23 = t23a;
    let mut t24 = t24a;
    let mut t25 = t24a;
    let mut t26 = t27a;
    let mut t27 = t27a;
    let mut t28 = t28a;
    let mut t29 = t28a;
    let mut t30 = t31a;
    let mut t31 = t31a;

    let mut t5a = r14v(m(sub(t6, t5), 11585));
    let mut t6a = r14v(m(add(t6, t5), 11585));
    let mut t9a = r14v(sub(m(t14, 6270), m(t9, 15137)));
    let mut t14a = r14v(add(m(t14, 15137), m(t9, 6270)));
    let mut t10a = r14v(sub(zero, add(m(t13, 15137), m(t10, 6270))));
    let mut t13a = r14v(sub(m(t13, 6270), m(t10, 15137)));
    let mut t17a = r14v(sub(m(t30, 3196), m(t17, 16069)));
    let mut t30a = r14v(add(m(t30, 16069), m(t17, 3196)));
    let mut t18a = r14v(sub(zero, add(m(t29, 16069), m(t18, 3196))));
    let mut t29a = r14v(sub(m(t29, 3196), m(t18, 16069)));
    let mut t21a = r14v(sub(m(t26, 13623), m(t21, 9102)));
    let mut t26a = r14v(add(m(t26, 9102), m(t21, 13623)));
    let mut t22a = r14v(sub(zero, add(m(t25, 9102), m(t22, 13623))));
    let mut t25a = r14v(sub(m(t25, 13623), m(t22, 9102)));

    t0a = add(t0, t7);
    let t1a = add(t1, t6a);
    let t2a = add(t2, t5a);
    let t3a = add(t3, t4);
    t4a = sub(t3, t4);
    t5 = sub(t2, t5a);
    t6 = sub(t1, t6a);
    t7a = sub(t0, t7);
    t8a = add(t8, t11);
    t9 = add(t9a, t10a);
    t10 = sub(t9a, t10a);
    t11a = sub(t8, t11);
    t12a = sub(t15, t12);
    t13 = sub(t14a, t13a);
    t14 = add(t14a, t13a);
    t15a = add(t15, t12);
    t16a = add(t16, t19);
    t17 = add(t17a, t18a);
    t18 = sub(t17a, t18a);
    t19a = sub(t16, t19);
    t20a = sub(t23, t20);
    t21 = sub(t22a, t21a);
    t22 = add(t22a, t21a);
    t23a = add(t23, t20);
    t24a = add(t24, t27);
    t25 = add(t25a, t26a);
    t26 = sub(t25a, t26a);
    t27a = sub(t24, t27);
    t28a = sub(t31, t28);
    t29 = sub(t30a, t29a);
    t30 = add(t30a, t29a);
    t31a = add(t31, t28);

    t10a = r14v(m(sub(t13, t10), 11585));
    t13a = r14v(m(add(t13, t10), 11585));
    t11 = r14v(m(sub(t12a, t11a), 11585));
    t12 = r14v(m(add(t12a, t11a), 11585));
    t18a = r14v(sub(m(t29, 6270), m(t18, 15137)));
    t29a = r14v(add(m(t29, 15137), m(t18, 6270)));
    t19 = r14v(sub(m(t28a, 6270), m(t19a, 15137)));
    t28 = r14v(add(m(t28a, 15137), m(t19a, 6270)));
    t20 = r14v(sub(zero, add(m(t27a, 15137), m(t20a, 6270))));
    t27 = r14v(sub(m(t27a, 6270), m(t20a, 15137)));
    t21a = r14v(sub(zero, add(m(t26, 15137), m(t21, 6270))));
    t26a = r14v(sub(m(t26, 6270), m(t21, 15137)));

    t0 = add(t0a, t15a);
    t1 = add(t1a, t14);
    t2 = add(t2a, t13a);
    t3 = add(t3a, t12);
    t4 = add(t4a, t11);
    t5a = add(t5, t10a);
    t6a = add(t6, t9);
    t7 = add(t7a, t8a);
    t8 = sub(t7a, t8a);
    t9a = sub(t6, t9);
    t10 = sub(t5, t10a);
    t11a = sub(t4a, t11);
    t12a = sub(t3a, t12);
    t13 = sub(t2a, t13a);
    t14a = sub(t1a, t14);
    t15 = sub(t0a, t15a);
    t16 = add(t16a, t23a);
    t17a = add(t17, t22);
    t18 = add(t18a, t21a);
    t19a = add(t19, t20);
    t20a = sub(t19, t20);
    t21 = sub(t18a, t21a);
    t22a = sub(t17, t22);
    t23 = sub(t16a, t23a);
    t24 = sub(t31a, t24a);
    t25a = sub(t30, t25);
    t26 = sub(t29a, t26a);
    t27a = sub(t28, t27);
    t28a = add(t28, t27);
    t29 = add(t29a, t26a);
    t30a = add(t30, t25);
    t31 = add(t31a, t24a);

    t20 = r14v(m(sub(t27a, t20a), 11585));
    t27 = r14v(m(add(t27a, t20a), 11585));
    t21a = r14v(m(sub(t26, t21), 11585));
    t26a = r14v(m(add(t26, t21), 11585));
    t22 = r14v(m(sub(t25a, t22a), 11585));
    t25 = r14v(m(add(t25a, t22a), 11585));
    t23a = r14v(m(sub(t24, t23), 11585));
    t24a = r14v(m(add(t24, t23), 11585));

    [
        add(t0, t31),
        add(t1, t30a),
        add(t2, t29),
        add(t3, t28a),
        add(t4, t27),
        add(t5a, t26a),
        add(t6a, t25),
        add(t7, t24a),
        add(t8, t23a),
        add(t9a, t22),
        add(t10, t21a),
        add(t11a, t20),
        add(t12a, t19a),
        add(t13, t18),
        add(t14a, t17a),
        add(t15, t16),
        sub(t15, t16),
        sub(t14a, t17a),
        sub(t13, t18),
        sub(t12a, t19a),
        sub(t11a, t20),
        sub(t10, t21a),
        sub(t9a, t22),
        sub(t8, t23a),
        sub(t7, t24a),
        sub(t6a, t25),
        sub(t5a, t26a),
        sub(t4, t27),
        sub(t3, t28a),
        sub(t2, t29),
        sub(t1, t30a),
        sub(t0, t31),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn idct32x32_add_avx2<T: ItxSample>(coefs: &mut [i32], dst: &mut [T], stride: usize, max: i32, eob: usize) -> bool {
    use std::arch::x86_64::*;
    let cp = coefs.as_mut_ptr();
    let zero = _mm256_setzero_si256();
    let lim = _mm256_set1_epi32(4000);
    let rnd6 = _mm256_set1_epi32(32);
    let vmax = _mm256_set1_epi32(max);

    // Fast path: eob <= 34 has all non-zero coefficients inside the top-left 8x8.
    if eob <= 34 {
        let mut s0 = [zero; 8];
        let mut amax = zero;
        for r in 0..8 {
            let v = _mm256_loadu_si256(cp.add(r * 32).cast());
            s0[r] = v;
            amax = _mm256_max_epi32(amax, _mm256_abs_epi32(v));
        }
        if _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(amax, lim))) != 0 {
            return false;
        }
        for r in 0..8 {
            _mm256_storeu_si256(cp.add(r * 32).cast(), zero);
        }
        let o0 = idct32_1d_8in_avx2(&s0);
        let base = dst.as_mut_ptr();
        for rs in 0..4 {
            let tr = transpose8x8_avx2([
                o0[rs * 8],
                o0[rs * 8 + 1],
                o0[rs * 8 + 2],
                o0[rs * 8 + 3],
                o0[rs * 8 + 4],
                o0[rs * 8 + 5],
                o0[rs * 8 + 6],
                o0[rs * 8 + 7],
            ]);
            let y = idct32_1d_8in_avx2(&tr);
            if T::IS_U8 {
                let base8 = base.cast::<u8>();
                for j in 0..32 {
                    let p = base8.add(j * stride + rs * 8);
                    let res = _mm256_srai_epi32::<6>(_mm256_add_epi32(y[j], rnd6));
                    let cur = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p.cast()));
                    let sum = _mm256_add_epi32(cur, res);
                    let p16 = _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(sum, sum)));
                    _mm_storel_epi64(p.cast(), _mm_packus_epi16(p16, p16));
                }
            } else {
                let base16 = base.cast::<u16>();
                for j in 0..32 {
                    let p = base16.add(j * stride + rs * 8);
                    let res = _mm256_srai_epi32::<6>(_mm256_add_epi32(y[j], rnd6));
                    let cur = _mm256_cvtepu16_epi32(_mm_loadu_si128(p.cast()));
                    let sum = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(cur, res), zero), vmax);
                    let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(sum, sum));
                    _mm_storeu_si128(p.cast(), _mm256_castsi256_si128(packed));
                }
            }
        }
        return true;
    }

    let mut strips = [[zero; 32]; 4];
    let mut ors = [zero; 4];
    let mut amax = zero;
    for r in 0..32 {
        for s in 0..4 {
            let v = _mm256_loadu_si256(cp.add(r * 32 + s * 8).cast());
            strips[s][r] = v;
            ors[s] = _mm256_or_si256(ors[s], v);
            amax = _mm256_max_epi32(amax, _mm256_abs_epi32(v));
        }
    }
    if _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(amax, lim))) != 0 {
        return false;
    }
    for r in 0..32 {
        for s in 0..4 {
            _mm256_storeu_si256(cp.add(r * 32 + s * 8).cast(), zero);
        }
    }

    // First pass: 1D 32-pt DCT on each non-zero 8-column strip.
    let mut o = [[zero; 32]; 4];
    for s in 0..4 {
        if _mm256_testz_si256(ors[s], ors[s]) == 0 {
            o[s] = idct32_1d_avx2(&strips[s]);
        }
    }

    // 32x32 transpose in 4x4 grid of 8x8 blocks:
    // `t[row_strip][col]` holds rows `row_strip*8..row_strip*8+8` across input col `col`.
    let mut t = [[zero; 32]; 4];
    for rs in 0..4 {
        for cs in 0..4 {
            if _mm256_testz_si256(ors[cs], ors[cs]) != 0 {
                continue;
            }
            let block = transpose8x8_avx2([
                o[cs][rs * 8],
                o[cs][rs * 8 + 1],
                o[cs][rs * 8 + 2],
                o[cs][rs * 8 + 3],
                o[cs][rs * 8 + 4],
                o[cs][rs * 8 + 5],
                o[cs][rs * 8 + 6],
                o[cs][rs * 8 + 7],
            ]);
            for k in 0..8 {
                t[rs][cs * 8 + k] = block[k];
            }
        }
    }

    // Second pass + round/clamp/add directly to `dst`.
    let base = dst.as_mut_ptr();
    for rs in 0..4 {
        let y = idct32_1d_avx2(&t[rs]);
        if T::IS_U8 {
            let base8 = base.cast::<u8>();
            for j in 0..32 {
                let p = base8.add(j * stride + rs * 8);
                let res = _mm256_srai_epi32::<6>(_mm256_add_epi32(y[j], rnd6));
                let cur = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p.cast()));
                let sum = _mm256_add_epi32(cur, res);
                let p16 = _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(sum, sum)));
                _mm_storel_epi64(p.cast(), _mm_packus_epi16(p16, p16));
            }
        } else {
            let base16 = base.cast::<u16>();
            for j in 0..32 {
                let p = base16.add(j * stride + rs * 8);
                let res = _mm256_srai_epi32::<6>(_mm256_add_epi32(y[j], rnd6));
                let cur = _mm256_cvtepu16_epi32(_mm_loadu_si128(p.cast()));
                let sum = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(cur, res), zero), vmax);
                let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(sum, sum));
                _mm_storeu_si128(p.cast(), _mm256_castsi256_si128(packed));
            }
        }
    }
    true
}

/// Adds the inverse transform of `coefs` (row-major n*n, n = 4<<tx_size) to `dst`,
/// clipping to bit depth `bd`, then zeroes `coefs`.
pub fn inverse_add(tx_size: usize, tx_type: usize, coefs: &mut [i32], dst: &mut [u16], stride: usize, eob: usize, bd: u32) {
    #[cfg(target_arch = "x86_64")]
    let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx2 = false;
    inverse_add_with(tx_size, tx_type, coefs, dst, stride, eob, bd, has_avx2);
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn inverse_add_with(
    tx_size: usize,
    tx_type: usize,
    coefs: &mut [i32],
    dst: &mut [u16],
    stride: usize,
    eob: usize,
    bd: u32,
    has_avx2: bool,
) {
    inverse_add_impl(tx_size, tx_type, coefs, dst, stride, eob, bd, has_avx2);
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn inverse_add_u8_with(
    tx_size: usize,
    tx_type: usize,
    coefs: &mut [i32],
    dst: &mut [u8],
    stride: usize,
    eob: usize,
    has_avx2: bool,
) {
    inverse_add_impl(tx_size, tx_type, coefs, dst, stride, eob, 8, has_avx2);
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn inverse_add_impl<T: ItxSample>(
    tx_size: usize,
    tx_type: usize,
    coefs: &mut [i32],
    dst: &mut [T],
    stride: usize,
    eob: usize,
    bd: u32,
    has_avx2: bool,
) {
    if eob == 0 {
        return;
    }
    let n = 4usize << tx_size;
    let tx_type = if tx_size == 3 { 0 } else { tx_type };
    let bits: usize = match tx_size {
        0 => 4,
        1 => 5,
        _ => 6,
    };
    let max = (1i64 << bd) - 1;

    // DC-only fast path for DCT_DCT (exact match to two 1D DC passes).
    if eob == 1 && tx_type == 0 {
        let c0 = coefs[0] as i64;
        coefs[0] = 0;
        if c0 == 0 {
            return;
        }
        let dc1 = r14(c0 * 11585) as i32 as i64;
        let dc2 = r14(dc1 * 11585);
        let v = (dc2 + (1i64 << (bits - 1))) >> bits;
        if T::IS_U8 {
            // SAFETY: `T` is `u8` (checked via `T::IS_U8`).
            let dst8 = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), dst.len()) };
            add_dc_block_u8(dst8, stride, n, v, has_avx2);
        } else {
            // SAFETY: `T` is `u16` (checked via `!T::IS_U8`).
            let dst16 = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u16>(), dst.len()) };
            add_dc_block(dst16, stride, n, v, max, has_avx2);
        }
        return;
    }

    // FFmpeg numbers the types DCT_DCT, DCT_ADST, ADST_DCT, ADST_ADST; the first (vertical) pass is ADST for 1 and 3
    let first_adst = tx_type == 1 || tx_type == 3;
    let second_adst = tx_type == 2 || tx_type == 3;

    #[cfg(target_arch = "x86_64")]
    if has_avx2 {
        // SAFETY: AVX2 checked above; `coefs.len() >= n*n` and `dst` holds an `n x n` block.
        let ok = unsafe {
            match tx_size {
                0 => idct4x4_add_avx2(coefs, dst, stride, max as i32, first_adst, second_adst),
                1 => idct8x8_add_avx2(coefs, dst, stride, max as i32, first_adst, second_adst),
                2 => idct16x16_add_avx2(coefs, dst, stride, max as i32, eob, first_adst, second_adst),
                _ => idct32x32_add_avx2(coefs, dst, stride, max as i32, eob),
            }
        };
        if ok {
            return;
        }
    }
    let _ = has_avx2;

    let mut tmp = std::mem::MaybeUninit::<[i64; 1024]>::uninit();
    // SAFETY: We initialize every `tmp[i * n + k]` for `i in 0..n, k in 0..n` in the loop below.
    let tmp = unsafe { std::slice::from_raw_parts_mut(tmp.as_mut_ptr().cast::<i64>(), n * n) };
    let mut inp = [0i64; 32];
    let mut out = [0i64; 32];

    for i in 0..n {
        let mut nz = 0i32;
        for x in 0..n {
            let v = coefs[x * n + i];
            coefs[x * n + i] = 0;
            inp[x] = v as i64;
            nz |= v;
        }
        if nz == 0 {
            tmp[i * n..i * n + n].fill(0);
            continue;
        }
        tx_1d(first_adst, n, &inp[..n], &mut out[..n]);
        for k in 0..n {
            tmp[i * n + k] = out[k] as i32 as i64;
        }
    }

    for i in 0..n {
        for x in 0..n {
            inp[x] = tmp[x * n + i];
        }
        tx_1d(second_adst, n, &inp[..n], &mut out[..n]);
        for j in 0..n {
            let v = (out[j] + (1i64 << (bits - 1))) >> bits;
            let p = &mut dst[j * stride + i];
            *p = T::from_i64((p.to_i64() + v).clamp(0, max));
        }
    }
}

fn iwht1d(v: [i64; 4], first: bool) -> [i64; 4] {
    let (mut t0, mut t1, mut t2, mut t3) = if first {
        (v[0] >> 2, v[3] >> 2, v[1] >> 2, v[2] >> 2)
    } else {
        (v[0], v[3], v[1], v[2])
    };

    t0 += t2;
    t3 -= t1;
    let t4 = (t0 - t3) >> 1;
    t1 = t4 - t1;
    t2 = t4 - t2;
    t0 -= t1;
    t3 += t2;

    [t0, t1, t2, t3]
}

/// 4x4 Walsh-Hadamard (lossless) inverse transform add (8-bit).
pub fn iwht_add_u8(coefs: &mut [i32], dst: &mut [u8], stride: usize, eob: usize) {
    if eob == 0 {
        return;
    }
    let mut tmp = [0i64; 16];
    for i in 0..4 {
        let v = [coefs[i] as i64, coefs[4 + i] as i64, coefs[8 + i] as i64, coefs[12 + i] as i64];
        let o = iwht1d(v, true);
        for k in 0..4 {
            tmp[i * 4 + k] = o[k] as i32 as i64;
        }
    }
    coefs[..16].fill(0);
    for i in 0..4 {
        let v = [tmp[i], tmp[4 + i], tmp[8 + i], tmp[12 + i]];
        let o = iwht1d(v, false);
        for j in 0..4 {
            let p = &mut dst[j * stride + i];
            *p = (*p as i64 + o[j]).clamp(0, 255) as u8;
        }
    }
}

/// 4x4 Walsh-Hadamard (lossless) inverse transform add.
pub fn iwht_add(coefs: &mut [i32], dst: &mut [u16], stride: usize, eob: usize, bd: u32) {
    if eob == 0 {
        return;
    }
    let max = (1i64 << bd) - 1;
    let mut tmp = [0i64; 16];

    for i in 0..4 {
        let v = [coefs[i] as i64, coefs[4 + i] as i64, coefs[8 + i] as i64, coefs[12 + i] as i64];
        let o = iwht1d(v, true);
        for k in 0..4 {
            tmp[i * 4 + k] = o[k] as i32 as i64;
        }
    }
    coefs[..16].fill(0);

    for i in 0..4 {
        let v = [tmp[i], tmp[4 + i], tmp[8 + i], tmp[12 + i]];
        let o = iwht1d(v, false);
        for j in 0..4 {
            let p = &mut dst[j * stride + i];
            *p = (*p as i64 + o[j]).clamp(0, max) as u16;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_only_8x8_adds_constant() {
        let mut coefs = [0i32; 64];
        coefs[0] = 64;
        let mut dst = [128u16; 64];
        inverse_add(1, 0, &mut coefs, &mut dst, 8, 1, 8);
        assert!(dst.iter().all(|&p| p == 129));
        assert!(coefs.iter().all(|&c| c == 0));
    }

    #[test]
    fn dc_only_4x4_clips_to_bit_depth() {
        let mut coefs = [0i32; 16];
        coefs[0] = 4000;
        let mut dst = [250u16; 16];
        inverse_add(0, 0, &mut coefs, &mut dst, 4, 1, 8);
        assert!(dst.iter().all(|&p| p == 255));
    }

    #[test]
    fn zero_block_is_noop() {
        let mut coefs = [0i32; 256];
        let mut dst = [77u16; 256];
        inverse_add(2, 3, &mut coefs, &mut dst, 16, 16, 10);
        assert!(dst.iter().all(|&p| p == 77));
        assert!(coefs.iter().all(|&c| c == 0));
    }

    #[test]
    fn zero_wht_is_noop() {
        let mut coefs = [0i32; 16];
        let mut dst = [5u16; 16];
        iwht_add(&mut coefs, &mut dst, 4, 16, 8);
        assert!(dst.iter().all(|&p| p == 5));
        assert!(coefs.iter().all(|&c| c == 0));
    }

    #[test]
    fn simd_and_dc_fast_paths_match_scalar() {
        let mut state = 0xCAFE_BABEu32;
        let mut next = || -> u32 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state
        };
        for &bd in &[8u32, 10, 12] {
            let max = (1i64 << bd) - 1;
            for tx_size in 0..4usize {
                let n = 4usize << tx_size;
                let bits = match tx_size {
                    0 => 4,
                    1 => 5,
                    _ => 6,
                };
                // Test DC-only fast path vs full 2D scalar transform
                for &dc in &[-20000i32, -513, -1, 0, 1, 64, 999, 20000] {
                    let mut c1 = vec![0i32; n * n];
                    c1[0] = dc;
                    let mut d1: Vec<u16> = (0..n * n).map(|_| (next() % (max as u32 + 1)) as u16).collect();
                    let mut d2 = d1.clone();
                    inverse_add(tx_size, 0, &mut c1, &mut d1, n, 1, bd);
                    // Scalar reference
                    let mut tmp = vec![0i64; n * n];
                    let mut inp = [0i64; 32];
                    let mut out = [0i64; 32];
                    inp[0] = dc as i64;
                    tx_1d(false, n, &inp[..n], &mut out[..n]);
                    for k in 0..n {
                        tmp[k] = out[k] as i32 as i64;
                    }
                    for i in 0..n {
                        inp[..n].fill(0);
                        inp[0] = tmp[i];
                        tx_1d(false, n, &inp[..n], &mut out[..n]);
                        for j in 0..n {
                            let v = (out[j] + (1i64 << (bits - 1))) >> bits;
                            d2[j * n + i] = (d2[j * n + i] as i64 + v).clamp(0, max) as u16;
                        }
                    }
                    assert_eq!(d1, d2, "DC mismatch bd={bd} tx={tx_size} dc={dc}");
                    assert!(c1.iter().all(|&x| x == 0));
                }
                // Test full 4x4, 8x8, 16x16, and 32x32 AVX2 (all 4 tx_types + sparse eob paths) vs scalar
                let max_tp = if tx_size == 3 { 1 } else { 4 };
                for tx_type in 0..max_tp {
                    let first_adst = tx_type == 1 || tx_type == 3;
                    let second_adst = tx_type == 2 || tx_type == 3;
                    for case in 0..6usize {
                        let mut c1 = vec![0i32; n * n];
                        let eob = if tx_type == 0 && tx_size == 2 && case < 2 {
                            for r in 0..8 {
                                for c in 0..8 {
                                    c1[r * 16 + c] = ((next() >> 16) as i16 as i32) / 16;
                                }
                            }
                            38
                        } else if tx_type == 0 && tx_size == 3 && case < 2 {
                            for r in 0..8 {
                                for c in 0..8 {
                                    c1[r * 32 + c] = ((next() >> 16) as i16 as i32) / 16;
                                }
                            }
                            34
                        } else {
                            for v in &mut c1 {
                                *v = ((next() >> 16) as i16 as i32) / 16;
                            }
                            n * n
                        };
                        let c2 = c1.clone();
                        let mut d1: Vec<u16> = (0..n * n).map(|_| (next() % (max as u32 + 1)) as u16).collect();
                        let mut d2 = d1.clone();
                        inverse_add(tx_size, tx_type, &mut c1, &mut d1, n, eob, bd);
                        let mut tmp = vec![0i64; n * n];
                        let mut inp = [0i64; 32];
                        let mut out = [0i64; 32];
                        for i in 0..n {
                            for x in 0..n {
                                inp[x] = c2[x * n + i] as i64;
                            }
                            tx_1d(first_adst, n, &inp[..n], &mut out[..n]);
                            for k in 0..n {
                                tmp[i * n + k] = out[k] as i32 as i64;
                            }
                        }
                        for i in 0..n {
                            for x in 0..n {
                                inp[x] = tmp[x * n + i];
                            }
                            tx_1d(second_adst, n, &inp[..n], &mut out[..n]);
                            for j in 0..n {
                                let v = (out[j] + (1i64 << (bits - 1))) >> bits;
                                d2[j * n + i] = (d2[j * n + i] as i64 + v).clamp(0, max) as u16;
                            }
                        }
                        assert_eq!(d1, d2, "ITX mismatch bd={bd} tx={tx_size} tp={tx_type} eob={eob}");
                        assert!(c1.iter().all(|&x| x == 0));
                        if bd == 8 {
                            let mut c8 = c2.clone();
                            let mut d8: Vec<u8> = d2.iter().map(|_| 0).collect();
                            for (dst8, src_idx) in d8.iter_mut().zip(0..n * n) {
                                // Reuse exact same initial pixels by running u16 vs u8 on fresh input.
                                *dst8 = (next() & 0xff) as u8;
                                let _ = src_idx;
                            }
                            let mut d16: Vec<u16> = d8.iter().map(|&v| v as u16).collect();
                            let mut c16 = c8.clone();
                            #[cfg(target_arch = "x86_64")]
                            let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
                            #[cfg(not(target_arch = "x86_64"))]
                            let has_avx2 = false;
                            inverse_add_u8_with(tx_size, tx_type, &mut c8, &mut d8, n, eob, has_avx2);
                            inverse_add_with(tx_size, tx_type, &mut c16, &mut d16, n, eob, 8, false);
                            let exp8: Vec<u8> = d16.iter().map(|&v| v as u8).collect();
                            assert_eq!(d8, exp8, "ITX u8 mismatch tx={tx_size} tp={tx_type} eob={eob}");
                            assert!(c8.iter().all(|&x| x == 0));
                        }
                    }
                }
            }
        }
    }
}
